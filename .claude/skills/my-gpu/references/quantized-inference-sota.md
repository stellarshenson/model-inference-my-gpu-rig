# Making Quantized Inference Faster - Final Design (Ada + Blackwell)

**Canonical SOTA Document**

## Abstract

Two recipes, by workload. **Encoders**: the fastest faithful path is `torch.compile` plus dynamic-activation quantization - naive quantization regresses (eager int8-dynamic 0.07x bf16) because the un-fused quant/scale kernels cost more than the low-precision matmul saves; compile fuses dequant into the GEMM and the same method reaches 2.57x eager bf16, 2.86x with sdpa stacked (748k tok/s, mmBERT-150M). On the PRO 6000 the block-scaled MXFP8 format goes further still - 771k tok/s (+19% over int8-dynamic, cosine 0.970) - because sm_120's 5th-gen tensor cores are first-class for exactly the NVFP4/MXFP8 family. At long sequences flex_attention takes over (s1024 bf16 701k tok/s, 1.48x sdpa - quant does not stack there), and AOTInductor packages the compiled encoder into a `.pt2` that serves warmup-free at 747k tok/s, displacing the TRT fp16 engine. **Decoders**: stay out of HF transformers entirely - the fused low-bit decode kernels torch lacks on sm_120 exist in the serving stacks (confirmed at source level in E28: a hand-built Marlin runs correctly on sm_120 yet loses to bf16 outside an engine - the "engine-only law"). vLLM serves every quant format on consumer Blackwell (NVFP4 12,528 tok/s at b128 - the study's best serving number; AWQ/GPTQ-int4 bs=1 +26-33% at 0.5B and 2.8x bf16 at 7B; fp8 +71-81% batched), and llama.cpp realizes the full bandwidth ordering (7B decode Q4_K_M 2.27-2.69x fp16, 3,317 tok/s aggregate at B32). **MoE is the capacity-class winner**: gpt-oss-120b (native MXFP4) runs one-card on the 96 GB at 242 tok/s bs=1 - 8.5x a dense 72B - and spills experts to host RAM on the 24 GB card at 24-32 tok/s (keep spill ≤ ~90% VRAM). At capacity limits quantization is the enabler, not an optimization: the 96 GB PRO 6000 runs Qwen2.5-72B only quantized - llama.cpp Q4_K_M 28.5 tok/s interactive, vLLM fp8 19.2 bs=1 / 275 b16. The two Blackwell cards pool for capacity but never for speed: WSL2 has no GPU P2P (NCCL falls back to host SHM), so TP-2, EP-2 and dual-card MoE all lose to the single big card - yet uneven layer split serves a 100.6 GB 123B Q6_K at 11.2 tok/s (ceiling → pooled ~120 GB) and uneven PP-2 lifts high-concurrency 72B serving to 832 tok/s aggregate at b64 (3x the solo record). The speculation file is closed with a law: speculative decoding pays only with a trained head (EAGLE-3, 2.11x on prose) or verbatim-copy output (generic draft 1.5-1.7x single-stream, 1.2x at p8); on prose every generic-draft configuration lost (0.24-0.61x) and the loss is structural - CUDA graphs already engage on the draft, host-side scheduling is flat, and the entire gate x length x sampling calibration frontier tops out at 0.54x. Quantized attention (SageAttention) only breaks even at multi-k contexts. int8/fp8 held cosine ≥ 0.993 and retrieval R@1/MRR vs bf16; fp4 is the first format to break that floor (0.89-0.91) and needs a task gate. Evidence: [`experiments/quantized-inference-experiments.md`](experiments/quantized-inference-experiments.md) (105 hypotheses, 29 rounds).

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
- **Decoder single-stream / local tools** - llama.cpp Q4_K_M: 7B decode 213 tok/s PRO 6000 / 110 PRO 4000 (2.3-2.7x fp16); build per [`recipes/r9-llamacpp-build-recipe.md`](recipes/r9-llamacpp-build-recipe.md)
- **Small-team endpoint (llama-server)** - `--parallel 8-32` slots + `--cache-type-k q8_0 --cache-type-v q8_0` (half the KV for 4-6% throughput): 70-78% of engine aggregate on a total-token basis, monotone to p32 (1,140 gen tok/s, 7B PRO 6000); the 24 GB PRO 4000 serves 16 users at reading speed (505 gen tok/s). Switch to vLLM when aggregate throughput dominates - continuous batching is ~8x slots at high concurrency
- **Shared-prefix serving** - keep vLLM's automatic prefix caching on (default): 4.26x wall-clock and 12.5x lower TTFT at hit-fraction 0.925 on a shared-system-prompt workload (E26-H92); benchmark rule - never measure a cached workload against a cold baseline
- **MoE, 120B-class on one card** - gpt-oss-120b native MXFP4 is resident in 60.6 GB on the PRO 6000: 242 tok/s bs=1 (8.5x a dense 72B at matched capacity class), 387 aggregate at p8; vLLM serves the same class via the MARLIN mxfp4 path on sm_120 (248.5 bs=1, 8,232 b64) - decode bills only active experts (~4.6x dense at matched bytes, with a ~2.15x routed-expert scatter tax; E24)
- **MoE on the 24 GB card** - llama.cpp `--n-cpu-moe`: full expert offload 24.3 tok/s, best point 32.4 at ncmoe=24 (21.9 GB resident); keep GPU spill ≤ ~90% VRAM - oversubscription hits a VMM-thrash cliff (E24-H83)
- **Hybrid MoE with an off-card embedding table (Qwen3.8-Flash-Next, 180B)** - vLLM nightly + PR 54129 on the PRO 6000 alone, the 47.68 GiB n-gram embedding table read from NVMe; with MTP speculative decoding (3 draft tokens, `--gpu-memory-utilization 0.95`) 79.43 GiB resident, KV for 293,317 tokens at the native 262,144 window (1.12 full-window requests) and bs=1 decode 89.3 tok/s, first token in 0.25 s; without MTP 74.35 GiB, KV for 488,743 tokens and 66.5 tok/s at short context, falling to ~46 tok/s over a 16k-token output; keep the checkpoint's sampling, not greedy (E30-H107/H108/H109); host driver 616.92 or later, because 596.72 corrupted cached Mamba states on prefix hits and turned agent replies into reasoning loops (DEF-ENV-11); [`recipes/r10-qwen38-flash-next-vllm.md`](recipes/r10-qwen38-flash-next-vllm.md)
- **Hybrid MoE, FreeToken option (Qwen3.8-Flash-Next, 180B) - the Star Colonel's recommendation** - FreeToken nightly (commit e0886ccfb) on the PRO 6000 alone with `--moe-strategy offload --moe-cache-auto --kv-reserve-tokens 262144 --ple-backend disk`: all 24,576 routed experts sit in the GPU cache, the n-gram table is read from the checkpoint files, KV for 363,712 tokens (1.39 full-window requests) and bs=1 decode 87.2 tok/s with first token in 1.23-2.08 s, 8.7% below the vLLM MTP 3 option (95.5 tok/s in the same session) because FreeToken has no speculative decoding for this model; support is merged upstream, so no engine patch is needed (E30-H110/H111); the E30 agent benchmark trial passed on it with reward 1 at up to 118,727 tokens of context, where the same trial on the vLLM MTP 3 option scored 0 (E30-H112, one trial per engine); [`recipes/r11-qwen38-flash-next-freetoken.md`](recipes/r11-qwen38-flash-next-freetoken.md)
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

Qwen3.8-Flash-Next (E30, PRO 6000 alone, vLLM nightly + PR 54129): NVFP4 experts with the FP8 per-layer-embedding table on NVMe, 74.35 GiB resident and 89.8 GiB on the card with KV for 488,743 tokens. bs=1 decode 66.5 / 66.4 / 62.1 tok/s over 4,096-token outputs (first token 0.20-0.22 s) and 47.5 tok/s mean over a 16,384-token output (54.8 in the first 1k tokens, ~46 from 5k on; a re-check after idle returned 66.5 with the card at 82-87 C near its 300 W limit). With MTP speculative decoding (3 draft tokens) at `--gpu-memory-utilization 0.95`, bs=1 decode is 89.3 / 86.8 / 91.1 tok/s over 1,024 / 4,096 / 4,096-token outputs (median 89.3, 1.34x; mean acceptance length 2.32-2.72), for 5.08 GiB more weights and a KV cache of 293,317 tokens (1.12 full-window requests). A 9,170-token prompt prefills in 7.97 s cold and 2.20 s with the prefix cached. Two greedy runs of a long code task never left the reasoning block (8,027 and 16,384 tokens, no answer), so the checkpoint's sampling (temperature 1.0, top_p 0.95, top_k 20) is part of the recipe. The load needs the whole card: sharing it with another process's ~74 GiB fails the engine's staging check. Under the agentic codegen benchmark (one Meta-Harness trial, 60 requests with a growing context, 86% of 1,597,263 prompt tokens from the prefix cache) decode averaged 75.8 tok/s and prefill 6,587 tok/s; the trial scored reward 0 at the 60-turn limit. A second trial with a `write_file` tool and no turn limit built an extension that passes every verifier check but does not work in use - a Galata screenshot shows its command failing because the widget has no `id` (reward 1, 212 turns, 211 requests, 12.8 M prompt tokens with 94% cached, 1.0 M generated, prefill 5,305 tok/s, decode 75-100 tok/s per request) but ended at the 4-hour timeout: with no `max_tokens` in the harness, replies whose thinking degenerated into repeated tokens ran to the 900 s client timeout and its retries, 195 of 238 request-minutes in 18 requests, and 97 of 212 replies carried no tool call, mostly past 58k tokens of context. Later trials cap every request at `max_tokens` 65,536 with `presence_penalty` 1.0. The reasoning loops of all four agent trials were a host-driver defect: on driver 596.72 a prefix-cache hit reused a corrupted cached Mamba state for some prompt shapes (12 of 15 fills of the 21,445-token, 4-tool request bad, fresh prefills always clean); driver 616.92 gives 0 bad fills in 18 with the same server and bs=1 MTP decode median 84.2 tok/s (DEF-ENV-11, `notebooks/03-kj-e30-degeneration-replay.ipynb`). The first agent trial on 616.92 (DeepSeek Harness) ran 44 coherent steps in 381 s (45 requests, 89% of 1.9 M prompt tokens cached, decode 85.3 tok/s) and ended with a confused reply at 62k tokens of context rather than a repetition loop; reward 0, build failed on two uncompiled type errors. The second (Meta-Harness) built a correct extension by step 144 in 40 minutes, then spent 83 steps past 99k tokens of context confused about its terminal, never confirmed the two-step `task_complete`, and ended with a Ctrl-D that exited the shell before the verifier ran (228 requests, 15.3 M prompt tokens 95% cached, decode 52.5 tok/s, no reward). The third (DeepSeek Harness with goal rounds, 2026-09-15) kept the run alive past the first reply without a tool call, but the model then distrusted its own tool results and produced a 65,536-token repetition runaway, the first on driver 616.92; reward 0 on the unchanged template, with the card throttled at 91 C. FreeToken nightly serves the same checkpoint on the PRO 6000 alone with every routed expert in its GPU cache (E30-H110/H111, 2026-09-15): serving 121 s after launch, KV for 363,712 tokens, bs=1 decode 88.1 / 87.2 / 75.5 tok/s over 4,096-token outputs (median 87.2; the third run slowed at 91 C) against 95.4 / 96.5 / 95.5 tok/s for vLLM with MTP 3 measured immediately before on the same card, first token 1.23-2.08 s against 0.23-0.28 s. The DeepSeek Harness goal-round agent trial passed on FreeToken with reward 1 in 94 steps and 1,283 s (E30-H112): context peaked at 118,727 tokens, the radix cache served 98.4% of 7,673,083 prompt tokens, and decode ran at a median 86.2 tok/s below 50,000 tokens of context, 48.2 at 50,000-100,000 and 57.4 above 100,000 with the card in thermal slowdown.

Speculative decoding - the closed file (E17/E22/E25/E29): generic 0.5B draft on a 7B prose target lost every way tested - 0.25x ungated, 0.49x gated (`--spec-draft-p-min 0.75`), 0.24x under `--parallel 8`, 0.98x on a 24x-ratio 72B target; the E29 closure proved the loss structural: CUDA graphs already engage on the draft (disabling them costs the spec path another 36.5%), host-side scheduling knobs are flat (-0.7%), and the full 32-point gate x length x sampling frontier tops out at 0.536x no-spec at (p-min 0, n-max 4, greedy) - short drafts and greedy alignment always win, but the draft forward cost dominates regardless. The two working exceptions: a trained head - vLLM EAGLE-3 2.11x on prose bs=1 (184.0 vs 87.1, acceptance length 2.64) - and copy-heavy output, where the same generic draft reaches 1.55-1.72x single-stream on verbatim-copy work (isolated on the second card, loose gate, long drafts n16-n32 at acceptance 0.94-0.97) and holds 1.21x at p8; ngram self-speculation hits 3.7-5x single-stream on verbatim work but collapses to 0.73x under b64 batching. Mixed copy workloads land at parity (0.98x) - the win exists only where output copies long spans.

Task accuracy (retrieval, 80 docs, Recall@1 / MRR / top-1 agreement vs bf16): quantization preserves quality. bge-m3 - bf16 0.713/0.768, int8-dynamic 0.725/0.782 (agree 0.938), fp8-dynamic 0.738/0.783 (agree 0.863), int8-weight 0.725/0.780 (agree 0.988). mmBERT (mean-pooled, weak retriever) - bf16 0.237/0.354, quant R@1 0.225-0.250 with lower ranking agreement (0.71-0.85) due to its compressed embedding geometry.

Larger model (bge-m3 560M, PRO 6000): fp8-dynamic + compile 386,240 (1.33x compiled bf16) beats int8-dynamic + compile 337,019 (1.16x).

## Setup

- **Hardware** - RTX PRO 4000 Blackwell (sm_120, 24 GB), RTX PRO 6000 Blackwell (sm_120, 96 GB), RTX 5000 Ada (sm_89, 32 GB)
- **Model storage** - weights are archived on the NAS share under `/mnt/nas-shared/models/<org>--<name>/` (files under their real names, flat, because the share refuses symlinks and hard links) with a markdown sidecar `<org>--<name>.md` beside each folder; nothing is read from the share during inference (NFS v3 soft mount, I/O errors under sustained writes, 3-4 MB/s reads after a large copy). A model under 256 GB is committed to host RAM (503 GB on the workstation; a tmpfs path when the engine memory-maps files); a larger model goes to RAM only as a placement the Star Colonel has approved for that model; an SSD copy under `~/.cache/huggingface/hub/models--<org>--<name>` (listed in `~/.cache/huggingface/NVME_PINNED`) is made only when the engine must memory-map the files from disk or the model does not fit in RAM. No `HF_HUB_CACHE` on the share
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
- **What env wiring does vLLM need on this host?** - FlashInfer JIT-compiles sm_120f kernels at engine start: export the [r0 env](recipes/r0-toolchain-env.md) - a conda-forge CUDA toolkit pinned to the serving venv's CUDA runtime plus gcc 13 in the persistent env `~/.conda/envs/cudabuild`, headers through `CPATH`, link libraries through `LIBRARY_PATH`. A pip CUDA tree fails the link (no `lib64`, no unversioned `libcudart.so`) and pairs mismatched nvcc and headers (E30). First engine init pays the JIT once (~60 s for dense models, ~6 min for an NVFP4 MoE), cached thereafter
- **vLLM or llama.cpp?** - llama.cpp for single-stream latency, instant start, tiny footprint, no Python; vLLM for concurrent serving (continuous batching, OpenAI API), on-the-fly fp8, embeddings, and the 72B capacity path; at 7B their int4 single-stream speeds are equal (116 vs 110 tok/s, 224 vs 213-226 on the PRO 6000)
- **Why not speculative decoding?** - because on prose it is structurally closed, and E29 proved why: it is not a CPU problem (CUDA graphs already engage on the draft; scheduling knobs flat) and not a tuning problem (the whole 32-point calibration frontier tops out at 0.54x) - the generic draft's forward cost dominates its acceptance economics. Use it in exactly two cases: a trained head (vLLM EAGLE-3, 2.11x on prose) or verbatim-copy output (generic draft 1.55-1.72x single-stream / 1.21x p8; ngram 3.7-5x single-stream but never under batching)
- **When do two cards beat one?** - only for capacity: layer split hosts > 96 GB GGUFs (123B Q6_K at 11.2 tok/s), uneven PP-2 triples high-concurrency 72B serving (832 tok/s b64), DP replication is near-lossless (0.98x matched sum). Never for speed: WSL2 has no P2P, so TP-2 runs at 0.5-0.6x the solo card, EP-2 at 0.96x TP-2, and dual-card MoE at ~0.5x solo - the SHM latency floor (~74 us) is the wall, not bandwidth
- **Why not SGLang, TensorRT-LLM, or MLC-LLM instead of vLLM?** - SGLang serves NVFP4 on sm_120 but at 0.70x vLLM bs=1 (default config) behind the most fragile dependency web of the study; TensorRT-LLM installs (2.5 GB wheel) but its import deadlocks in MPI_Init under Docker/WSL2 - unusable here; MLC-LLM's wheel chain is broken out of the box (pypi stubs, `libtvm.so` missing from the real wheels, cu128-only). vLLM is the serving default on this class of machine by elimination as much as by merit
- **What about quantizing attention (SageAttention)?** - runs on sm_120 (v1, Triton) but only helps at multi-k-token contexts; at s256 it is 16-25% slower and it silently ignores attention masks, so it is wrong for sliding-window models (mmBERT cosine 0.86). Full-attention models at s1024+: break-even

## Implementation

- **Worker** - [`qbench_worker.py`](../src/scripts/qbench_worker.py): builds model per method, applies `torch.compile`, times with CUDA events, computes the fidelity fingerprint
- **Orchestrator** - [`run_matrix.py`](../src/scripts/run_matrix.py): per-GPU config lists, subprocess isolation, per-config timeout
- **Alternative stacks** - [`qbench_alt.py`](../src/scripts/qbench_alt.py) (gemlite/bnb), [`qbench_vllm.py`](../src/scripts/qbench_vllm.py) (vLLM decode/embed), [`qbench_trt.py`](../src/scripts/qbench_trt.py) + [`export_mmbert_onnx.py`](../src/scripts/export_mmbert_onnx.py) (TensorRT); llama.cpp via `llama-bench`/`llama-batched-bench` from the source build
- **Build recipe** - [`recipes/r9-llamacpp-build-recipe.md`](recipes/r9-llamacpp-build-recipe.md): pip CUDA 13 + conda gcc 13 toolchain for a host with no system compiler; vLLM's FlashInfer JIT uses the conda CUDA env in [`recipes/r0-toolchain-env.md`](recipes/r0-toolchain-env.md)
- **Serving benchmarks** - [`qbench_openai_stream.py`](../src/scripts/qbench_openai_stream.py) (bs=1 forced-length decode over any OpenAI-compatible endpoint, per-window decode curve) and [`qbench_codegen.py`](../src/scripts/qbench_codegen.py) (`make bench_codegen`: repeatable codegen task from frozen prompts, files scored against a fixed checklist); agent-harness variant specified in [`experiments/e30-agentic-codegen-benchmark-spec.md`](experiments/e30-agentic-codegen-benchmark-spec.md)
- **Analysis** - [`notebooks/02-kj-quantized-inference-experiments.ipynb`](../notebooks/02-kj-quantized-inference-experiments.ipynb): loads results, fidelity guardrail, per-lever tables and charts
- **Evidence** - [`experiments/quantized-inference-experiments.md`](experiments/quantized-inference-experiments.md) (105 hypotheses, 29 rounds)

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

The winning configurations ship as standalone copy-paste recipes, one file each in [`recipes/`](recipes/) - headline number, the verbatim tested incantation, operating points and a portability note per file. Two globals: pin the GPU with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<nvidia-smi idx>` before importing torch or launching an engine, and on a bare host export the r0 env before any vLLM launch.

- [`r0-toolchain-env.md`](recipes/r0-toolchain-env.md) - JIT toolchain env for a bare host (conda-forge CUDA + gcc in one persistent env); prerequisite for every vLLM recipe
- [`r1-encoder-compile-quant.md`](recipes/r1-encoder-compile-quant.md) - encoder throughput: torch.compile + int8-dynamic/MXFP8 (771k tok/s record)
- [`r2-encoder-flex-attention.md`](recipes/r2-encoder-flex-attention.md) - encoder long sequences: flex_attention at s1024+ (1.48x sdpa)
- [`r3-encoder-aoti-package.md`](recipes/r3-encoder-aoti-package.md) - warmup-free encoder deployment: AOTI .pt2 (747k tok/s, zero JIT)
- [`r4-vllm-serving-quant-ladder.md`](recipes/r4-vllm-serving-quant-ladder.md) - decoder serving: vLLM NVFP4 -> fp8 -> int4 (12,528 tok/s b128)
- [`r5-llamacpp-local-endpoint.md`](recipes/r5-llamacpp-local-endpoint.md) - single-stream + small-team endpoint: llama.cpp / llama-server (run side)
- [`r6-moe-120b.md`](recipes/r6-moe-120b.md) - the 120B capacity class on one card + expert spill on 24 GB
- [`r7-dual-card-capacity.md`](recipes/r7-dual-card-capacity.md) - pooling two cards for capacity: layer split > 96 GB, uneven PP-2
- [`r8-speculative-decoding.md`](recipes/r8-speculative-decoding.md) - the two speculation cases that pay: EAGLE-3 and verbatim-copy
- [`r9-llamacpp-build-recipe.md`](recipes/r9-llamacpp-build-recipe.md) - llama.cpp CUDA source build for a host with no system toolchain (build side)
- [`r10-qwen38-flash-next-vllm.md`](recipes/r10-qwen38-flash-next-vllm.md) - Qwen3.8-Flash-Next 180B on one 96 GB card at 262k context: embedding table on NVMe, MTP speculative decoding (89.3 tok/s bs=1)
- [`r11-qwen38-flash-next-freetoken.md`](recipes/r11-qwen38-flash-next-freetoken.md) - Qwen3.8-Flash-Next on one 96 GB card with FreeToken, the Star Colonel's recommendation: every expert in the GPU cache, table read from disk (87.2 tok/s bs=1, no patch)

## Bibliography

<span id="ref1">ref1</span> - torchao inference workflow + roofline: [github.com/pytorch/ao/blob/main/docs/source/workflows/inference.md](https://github.com/pytorch/ao/blob/main/docs/source/workflows/inference.md)
<span id="ref2">ref2</span> - PyTorch blog, accelerating LLM inference: [pytorch.org/blog/accelerating-llm-inference](https://pytorch.org/blog/accelerating-llm-inference/)
<span id="ref3">ref3</span> - HF Transformers torchao integration: [huggingface.co/docs/transformers/main/en/quantization/torchao](https://huggingface.co/docs/transformers/main/en/quantization/torchao)
<span id="ref6">ref6</span> - vLLM #28234, dynamic FP8 slower than bf16 on RTX 5090 sm_120: [github.com/vllm-project/vllm/issues/28234](https://github.com/vllm-project/vllm/issues/28234)
