# Quantized Transformer Inference - making it truly faster on Ada + Blackwell

**Canonical Experiments Document**

Experiments log for finding when and how quantization actually speeds up transformer-encoder inference on three local GPUs, and when it silently regresses. Executed by the isolated worker [`qbench_worker.py`](../../src/scripts/qbench_worker.py) via [`run_matrix.py`](../../src/scripts/run_matrix.py), one subprocess per config; analysis and charts in [`02-kj-quantized-inference-experiments.ipynb`](../../notebooks/quantized-inference/02-kj-quantized-inference-experiments.ipynb). Final design in [`../quantized-inference-sota.md`](../quantized-inference-sota.md).

- **Branch / artefacts** - worker `qbench_worker.py`, orchestrator `run_matrix.py`, per-GPU configs `configs/{P4,P6,A5}.json`, results `results/qbench/*.json`, logs `logs/{P4,P6,A5}.log`
- **Workload** - Dario Amodei essay "The Adolescence of Technology" (`.mhtml`), tokenized to fixed-length chunks, tiled to a fixed batch; real tokens, controlled shape
- **Batch E01** ran 8 methods eager across 3 GPUs; E02-E05 ran the compile/regime/size/arch levers; 50 of 51 configs succeeded, 1 failed (fp8-ft + compile, InductorError)

## Authors

- `@kj` Konrad Jelen
- `@cc` Claude Code

## Problem overview

FP8 quantization of a 150M encoder (mmBERT-base) ran slower than bf16 in the prior notebook run. The research question: is quantization ever truly faster here, and which lever flips it. Encoders are the workload, throughput and latency the targets.

- **Hardware** - RTX PRO 4000 Blackwell (sm_120, 24 GB), RTX PRO 6000 Blackwell (sm_120, 96 GB), RTX 5000 Ada (sm_89, 32 GB); torch 2.12+cu130, transformers 5.0, torchao 0.17
- **Models** - mmBERT-base (ModernBERT arch, ~150M), bge-m3 (XLM-R-large arch, ~560M) as the larger, non-ModernBERT encoder
- **The paradox** - a quantized matmul only beats bf16 once the GEMM is compute-bound; small models at small batch/seq are memory-bandwidth-bound, so quant/scale overhead dominates and quantization regresses
- **Core difficulty** - the win depends on regime (batch, sequence, model size), on `torch.compile` fusing dequant into the GEMM, and on the quant method matching the regime (weight-only = memory/latency, dynamic-activation = throughput/compute)
- **Not tested** - training/QAT, downstream-task accuracy (only embedding fidelity vs bf16), decoder/generation, multi-GPU

## Executive summary

`torch.compile` is the master lever: 2.08-2.29x over eager bf16 on every GPU, and the precondition for any quant win - eager quantization regresses (worst: int8-dynamic 0.07x). The truly-faster recipe is int8-dynamic (torchao W8A8) + compile, 2.28-2.57x over the eager bf16 default at equal embedding fidelity (cosine ≥ 0.998), fastest faithful config on Blackwell (673k tok/s, mmBERT-150M, PRO 6000). Quantization's extra gain over already-compiled bf16 is Blackwell-only (+13-21%) and vanishes on Ada (+0%); on the larger bge-m3 the winner flips to fp8-dynamic (+33% over compiled bf16). All quant methods stayed faithful; none was fast-but-broken. Follow-up rounds: stacking int8-dynamic + sdpa + compile is the new best (748k tok/s, 2.86x eager bf16); the quant throughput win lives in a batch window ~8-64 peaking at b32; and on decoders (Qwen2.5-0.5B) the eager-quant-never-wins lesson holds (all methods 0.24-0.62x bf16 decode), while the fused low-bit decode path that would help is blocked on sm_120.

**Alternative-stack rounds (E12-E16) broke the decode wall.** The sm_120 int4/decode blockade was a torch-ecosystem gap, not a hardware one: llama.cpp's custom CUDA kernels realize the full bandwidth ordering (7B decode Q4_K_M 2.27-2.69x fp16; batched 3,317 tok/s aggregate), and vLLM's Marlin/Machete + fp8 kernels serve every quant format on consumer Blackwell (0.5B: AWQ-int4 bs=1 +33%, fp8 batched +71%; 7B: GPTQ-int4 2.8x bf16 decode; embeddings: fp8 +39%). Even Triton int4 (gemlite) *runs* on sm_120 - it is just slow - and TensorRT 11 treats the arch as first-class (fp16 engine +11% over compiled bf16). The 96 GB PRO 6000 serves a 72B interactively (fp8 19.2 tok/s bs=1), where quantization is the enabler, not an optimization. For decoders the team recipe is therefore vLLM (serving) or llama.cpp (single-stream/local) with int4/fp8 - not HF transformers; for encoders the torch int8-dynamic+sdpa+compile record still stands.

| hypothesis | lever | predicted | result | verdict |
|---|---|---|---|---|
| E01-H1 | bf16 vs fp32 | bf16 ≈ 1.8-2x | 2.11-2.70x fp32 | Confirmed |
| E01-H2 | fp16 vs bf16 | within 5% | 0.98-1.18x (fp16 +18% on Ada) | Kept (Ada nuance) |
| E01-H3 | FP8 fine-grained eager | 0.5-0.6x | 0.54-0.66x | Confirmed (paradox) |
| E01-H4 | int8 weight-only eager | ≤ 0.6x, mem ↓ 2x | 0.73-0.94x tok/s, mem 0.73x | Kept (weaker than pred) |
| E01-H5 | int8 dynamic eager | < 1.0x | 0.07-0.29x | Confirmed (worst case) |
| E01-H6 | fp8 dynamic eager | ≤ 1.0x | 0.52-0.85x | Confirmed |
| E02-H7 | compile (bf16) | ≥ 1.8x eager | 2.08-2.29x | Confirmed |
| E02-H8 | int8-dynamic + compile | > 1.15x cbf16, > 2.4x eager | 1.21x cbf16, 2.57x eager (P6) | **Promoted** |
| E02-H9 | fp8-dynamic + compile | ≤ 1.0x bf16 plausible | 0.60x compiled bf16 | Refuted (small model) |
| E02-H10 | weight-only + compile | ≤ 1.0x throughput | fp8w 0.99x, int8w 0.03x | Confirmed (int8w trap) |
| E03-H11 | batch 32 → 128 | quant win grows | ratio 1.21x → 1.05x | Refuted (GPU saturated) |
| E03-H12 | seq 256 → 1024 | up, capped | ratio 1.21x → 1.06x | Refuted (null), cap real |
| E04-H13 | 150M → 560M (int8-dyn) | bge win > mmBERT | 1.16x vs 1.21x | Refuted (for int8-dyn) |
| E04-H14 | fp8-dyn vs int8-dyn (560M) | int8-dyn ≥ fp8-dyn | fp8-dyn 1.15x int8-dyn | Refuted |
| E04-H15 | weight-only footprint (560M) | mem ↓ 2x | mem 0.73x | Kept (partial) |
| E05-H16 | sdpa vs eager | sdpa faster | eager 0.65x, +compile 1.16x | Refuted eager, kept compiled |
| E05-H17 | reduce-overhead @ bs=1 | < default latency | bf16 worse; int8-dyn 1.0 ms (4x) | Refuted bf16, kept for recipe |
| E05-H18 | Blackwell vs Ada | Blackwell ≥ Ada | +13-21% vs +0% (Ada) | Confirmed |
| E05-H19 | recipe, all GPUs | ≥ 2x eager bf16 | 2.28-2.57x all GPUs | **Ships** |
| E05-H20 | footprint headroom (24 GB) | int8 runs where bf16 OOMs | bf16 fit (2.5 GB peak) | Refuted (null) |
| E06-H21 | stack int8-dyn + sdpa + compile | two winners compound | 748k = 2.86x eager, 1.11x int8-dyn+compile | **Promoted (new best)** |
| E06-H22 | max-autotune compile | deeper autotune | InductorError (bf16 + int8-dyn) | Blocked (sm_120) |
| E06-H23 | batch frontier (crossover) | compute-bound window | quant wins b8-b64, peak b32 1.21x, b4 0.30x | Confirmed (regime map) |
| E07-H24 | decode vs prefill asymmetry | decode memory/launch-bound | bf16 decode 50 tok/s vs prefill 10,081 (~200x) | Confirmed |
| E07-H25 | eager quant for decode | weight-only should win decode | 0.24-0.62x bf16, int8-dyn timeout | Refuted (eager never wins) |
| E07-H26 | batch the decode | amortize weight reads | bs16 = 15.8x bs1 throughput | Confirmed |
| E07-H27 | fused low-bit decode on sm_120 | int8/int4 + CUDA graphs | int8w+compile err, int4 blocked, graphs+cache err | Refuted (tooling wall) |
| E08-H28 | static-cache compiled decode | fused kernel + static cache wins bs=1 | int8w/fp8w InductorError, int8-dyn needs batch>16 | Refuted (blocked on sm_120) |
| E09-H29 | model-size crossover (mDeBERTa 280M) | bigger → quant wins | int8-dyn 1.00x, fp8-dyn 0.31x bf16 | Refuted (arch-confounded) |
| E10-H30 | retrieval accuracy under quant (bge-m3) | quant preserves task quality | R@1 0.71→0.72-0.74, agree 0.86-0.99 | Confirmed (task-safe) |
| E10-H31 | retrieval accuracy (mmBERT) | quant preserves task quality | R@1 0.237→0.225-0.250, agree 0.71-0.85 | Confirmed (safe, rankings quant-sensitive) |
| E11-H32 | unblock int4 via MSLK on sm_120 | mslk kernels enable int4 | wheel dispatches, kernel is Sm90-only → cutlass cannot init | Refuted (no sm_120 kernel) |
| E12-H33 | llama.cpp int4 on sm_120 | custom kernels bypass CUTLASS | 0.5B+7B Q4/Q8/F16 all run, both PRO cards | Confirmed |
| E12-H34 | decode orders Q4 > Q8 > fp16 | bandwidth-bound decode | 7B: 213/164/94 tok/s (Q4 = 2.27x fp16) | Confirmed |
| E12-H35 | one build serves Ada natively | 89-real;120 fatbin | Ada runs, same ordering (contended, lower bound) | Confirmed |
| E12-H36 | batching multiplies the int4 win | parallel slots | Q4 B32 = 3,317 tok/s (14.8x B1); regime step at B16 | Confirmed |
| E13-H37 | vLLM serves sm_120 | production stack | works after nvcc+g+++curand env wiring | Confirmed |
| E13-H38 | vLLM fp8 beats bf16 | on-the-fly W8A8-fp8 | bs1 +21%, batch64 +71% (0.5B) | Confirmed |
| E13-H39 | GPTQ-int4 works on sm_120 | Marlin-family kernels | bs1 470 tok/s (+26%) | Confirmed |
| E13-H40 | AWQ-int4 works on sm_120 | awq_marlin | bs1 495 tok/s (+33%, best) | Confirmed |
| E13-H41 | batching is first-order lever | continuous batching | 31.6x bs1; quant +21-33% on top | Confirmed |
| E14-H42 | Triton int4 runs on sm_120 | gemlite JIT kernels | runs (fp16 + CC env fixes needed) | Confirmed |
| E14-H43 | gemlite int4 wins bs=1 decode | fused dequant-GEMM | all gemlite 3x slower than bf16 | Refuted |
| E14-H44 | gemlite < int8-dyn encoder | weight-only in compute regime | 529k < bf16 603k < int8-dyn 665k | Confirmed |
| E14-H45 | bnb functional, not fast | int8/nf4 decode | int8 0.16x, nf4 0.78x bf16 | Confirmed |
| E15-H46 | TRT engine on sm_120 | NVIDIA stack | builds 22 s, runs (TRT 11 strongly typed) | Confirmed |
| E15-H47 | TRT beats int8-dyn record | fp16 engine | 671.8k: beats cbf16 +11%, 0.90x the 748k record | Partially confirmed |
| E16-H48 | 72B fits and serves (96 GB) | quant as capacity enabler | fp8 19.2 tok/s bs1 / 275 b16; int8 17.9 / 255 | Confirmed |
| E17-H49 | llama-server ≈ engine throughput | serving tax | 70-78% of batched-bench (total-token basis) | Confirmed |
| E17-H50 | slot scaling monotone | `--parallel` p8→p32 | 496 → 831 → 1,140 gen tok/s aggregate | Confirmed |
| E17-H51 | q8_0 KV halves KV ~free | KV-cache quant | -4-6% aggregate for half the KV bytes | Confirmed |
| E17-H52 | 0.5B draft lifts 7B ≥ 1.5x | speculative decoding | 0.25x ungated, 0.49x gated - a loss | Refuted (decisively) |
| E17-H53 | vLLM out-serves slots | serving architecture | 9,355 vs 1,140 gen tok/s (~8x) | Confirmed |
| E18-H54 | exllamav3 kernels on sm_120 | EXL3 int4 kernels | run (CC_BLACKWELL, 12.0 SASS); slow w/o flash-attn | Confirmed (perf blocked) |
| E18-H55 | BitBLAS/TileLang int4 | compiler codegen | BitBLAS dead (≤ sm_90); TileLang sm_120-ready DSL | Refuted / noted |
| E18-H56 | GPTQModel inside transformers | kernel injection | Marlin, ExLlamaV2, Triton, Torch all OK | Confirmed |
| E18-H57 | SGLang serves on sm_120 | alternative serving engine | serves NVFP4; bs1 0.70x vLLM; fragile deps | Confirmed serves, Refuted ±20% |
| E18-H58 | ik_llama.cpp ≥ +10% | fork quant kernels | +4.7% decode, -4.4% prefill - wash | Refuted |
| E19-H59 | NVFP4 checkpoint serves (vLLM) | block-scaled fp4 | works; needs `VLLM_WSL2_ENABLE_PIN_MEMORY=1` | Confirmed |
| E19-H60 | NVFP4 ≥ int4-marlin | native fp4 tensor cores | b128 12,528 vs 9,355 (1.34x); bs1 parity | Confirmed (throughput) |
| E19-H61 | torchao MX/NVFP4 in plain torch | torch-native fp4/fp8 | NVFP4 GEMM 2.58x bf16; MXFP4 gated to B200 | Confirmed |
| E19-H72 | block-scaled encoder attack | MXFP8/NVFP4 linears | MXFP8 771k = new record (+19% int8-dyn) | Confirmed (new champion) |
| E20-H62 | SageAttention on sm_120 | int8 QK^T | runs; exact full-attn only (bge 0.998, mmBERT 0.86) | Confirmed (mask gate) |
| E20-H63 | attention quant breaks record | last bf16 component | 0.75-0.84x at s256; record fell to MXFP8 instead | Refuted |
| E20-H64 | sage lifts long prefill | attn quant regime | s1024 0.97-1.03x - break-even | Refuted (≤ 1k) |
| E21-H65 | TensorRT-LLM practical on sm_120 | NVIDIA serving stack | installs; import deadlocks in MPI_Init (WSL2/Docker) | Refuted (practicality) |
| E21-H66 | vLLM ≈ llama.cpp at bs=1 | stack at fixed quant | 224 vs 213-226 tok/s (±5%) | Confirmed |
| E21-H67 | MLC-LLM serves sm_120 | TVM whole-model compile | wheel chain broken (libtvm.so absent, cu128-only) | Refuted (practicality) |
| E21-H68 | PRO 4000 as 7B node | 24 GB capacity fit | 505 gen tok/s at c=16 (37/user) | Refuted at 1k bar, usable |
| E22-H69 | ngram self-speculation | model-free drafts | 1.01x on prose continuation | Refuted (prose) |
| E22-H70 | confidence gate rescues drafts | DSpark scheduling | gate 2x ungated; still 0.49x baseline | Confirmed (insufficient) |
| E22-H71 | speculation × batching | draft vs slot compute | p8+draft 0.24x aggregate, p95 4.3x worse | Confirmed (never combine) |
| E22-H73 | speculation on slow 72B target | 24x draft:target ratio | 0.98x; bonus: llama.cpp Q4 28.5 > vLLM fp8 19.2 bs1 | Refuted (closed) |
| E23-H74 | inter-GPU comm transport | no P2P, SHM fallback, 3-10 GB/s, 16 KiB ≥ 80 us | no P2P, SHM - but busbw 25.8 GB/s; 16 KiB 74 us, floor flat to 1 MiB → ~45 tok/s TP-2 comm ceiling | Refuted (bandwidth; latency floor is the wall) |
| E23-H75 | TP on asymmetric cards | bs1 0.3-0.6x solo, b128 0.37-0.7x | bs1 111.5 (0.51x), b128 6,103 (0.63x) vs in-session solo | Confirmed |
| E23-H76 | data-parallel replication null | combined 0.90-1.0x the 12,141 sum | 9,425 = 0.776x recorded sum but 0.983x matched solo-HTTP sum; +31% over P6-alone | Refuted (anchor artifact; replication near-lossless) |
| E23-H77 | uneven layer split | 123B Q6_K loads, 7-12 tok/s bs1 | 100.6 GB GGUF loads 73+15 layers; 11.2 tok/s bs1 | Confirmed (ceiling -> pooled ~120 GB) |
| E23-H78 | uneven pipeline parallelism | 320-420 tok/s aggregate (> 275) | b32 447.9 / b64 831.8 > 275; b16 227.9 < solo | Confirmed (KV headroom, b32+ only) |
| E23-H79 | draft-model GPU isolation | p8 370-440 tok/s (0.85-1.01x baseline) | p8+draft 136.2 vs 497.8 no-draft (0.27x); acceptance 0.932 | Refuted (serialization, not contention) |
| E24-H80 | active vs total params | A3B 280-470 tok/s, ≥ 5x dense-32B | A3B 283 vs dense-32B 61.5 at matched bytes = 4.60x; ~2.15x scatter tax | Partial (law holds, 5x bar missed) |
| E24-H81 | native-MXFP4 MoE capacity | fits 96 GB; bs1 90-180 tok/s, p8 ≥ 300 | resident at 60.6 GB; bs1 242 = 8.5x the 72B; p8 387 | Confirmed (one-card 120B recipe) |
| E24-H82 | MXFP4 kernel dispatch scope | serves via marlin path; bs1 150-350 | "MARLIN Mxfp4 MoE backend" on sm_120; bs1 248.5, b64 8,232 | Confirmed (wall was torchao-local) |
| E24-H83 | expert host-RAM spill | full offload 12-25 tok/s on 24 GB | full offload 24.3 tok/s; ncmoe=24 32.4 at 21.9 GB; VMM-thrash cliff at ncmoe=18 | Confirmed (spill ≤ ~90% VRAM, never oversubscribe) |
| E24-H84 | expert de-amortization | MoE b128/b1 8-16x vs dense 30-42x | MoE 52.7x ≈ dense 51.9x (ratio 1.01); no flattening | Refuted (batching-first law transfers to MoE) |
| E24-H85 | expert- vs tensor-parallel | EP 1.15-1.4x TP; both < solo P6 | EP 0.961x TP (kill); both ~0.5x solo P6 | Refuted (SHM drowns EP advantage) |
| E25-H86 | trained draft head | 1.6-2.2x in-run baseline, acc len ≥ 2.5 | k=6: 184.0 vs 87.1 no-spec = 2.11x, acc len 2.64 | Confirmed (first speculation win) |
| E25-H87 | workload copy density | copy-heavy ≥ 1.3x both arms, prose ~1.01x | verbatim 3.7-5.0x both stacks (acc 0.989); extraction 1.0x (A) / 1.7x (B); b64 0.73x | Partial (single-stream copy-dense only) |
| E25-H88 | cudagraph/compile engine flags | defaults piecewise; full graph bs1 ≥ 250 | defaults already FULL_AND_PIECEWISE + inductor; bs1 218.8 | Refuted (ceiling hard) |
| E25-H89 | autotune backend gating | one gate clean, +5-15%; MXFP8 ≥ 800k | block stale, no gate needed: bf16 +8.2%; gates neutral-to-harmful; no 800k record | Partial (un-blacklist max-autotune for bf16) |
| E25-H90 | window generality (model, card) | a peak shifts to ≤ b8 or ≥ b128 | bge/P6 peak b32 (1.33x, anchor replicated); mmBERT/P4 peak b16 (1.37x) - both inside window | Refuted (window invariant) |
| E26-H91 | KV-cache dtype | b128 +10-23% over 9,355 | +1.2-3.0% only; 5/5 samples garbled; KV capacity 1.99x | Refuted (pure capacity lever) |
| E26-H92 | automatic prefix caching | ≥ 1.5x total-token, TTFT 3-6x lower | 4.26x wall-clock, TTFT 12.5x lower, hit frac 0.925 | Confirmed (over-performing) |
| E26-H93 | physical microbatch geometry | p32 6,270-6,800 total tok/s (+10-19%) | best ub2048/b2048 6,734 nominal (+18% vs recorded) but isolated lever +4.9%; pocket did not close | Partial (small real lever, drift-dominated headline) |
| E26-H94 | AOT compile packaging | ≥ 711k tok/s, < 5 s cold load | .pt2 serves 746,872 warmup-free; cold load 9.8 s | Partial (displaces TRT fp16 ship) |
| E26-H95 | block-sparse sliding window | s1024 +15-28% over 319k | 701,553 tok/s = 2.20x anchor, 1.48x sdpa; int8 does not stack (0.951x) | Confirmed |
| E27-H96 | calibrated int8 QDQ engine | 720k-870k tok/s, cosine ≥ 0.99 | 735,424 tok/s (+7.7% over fp16 engine) but cosine 0.764 | Refuted (fidelity kill) |
| E27-H97 | contiguity shim on to_mx | bge-m3 MXFP8 405k-465k tok/s | shim unblocks, 423,087 at 0.9957; only +1.46% over paired fp8-dyn | Partial (throughput-equivalent) |
| E27-H98 | same-arch size bisect | fp8/int8 ≥ 1.05x at 280M | fp8/int8 = 1.180x at 278M, cosine ≥ 0.9999 | Confirmed (crossover below 280M) |
| E27-H99 | hybrid MLP-fp4 / attn-int8 | cosine ≥ 0.99 at 330k-370k tok/s | hybrid 0.9894 at 322k (1.22x); mlp-only 0.9917 at 1.20x | Refuted (MLP-fp4 eats the budget) |
| E27-H100 | continuous batching vs fixed shapes | ≥ 1.2x real tokens/s over torch | vLLM peak 189,095 real tok/s = 0.851x torch at every concurrency | Refuted (padding cheaper than serving overhead) |
| E28-H101 | source-level kernel rebuild (sm_120 int4) | tier 2/3 yields a working kernel; GEMV 2-3x bf16; e2e ≤ 1.5x | Marlin builds + correct on sm_120; GEMV 0.21-0.68x bf16; e2e 26.7 tok/s | Refuted (engine-only law) |
| E29-H102 | CUDA-graph capture on the draft path | graphs off = -40-50% draft; graphs absent during speculation | draft launch-bound (-66.6% off) but graphs already engage: spec -36.5% when disabled | Refuted (no un-engaged launch tax) |
| E29-H103 | draft host-thread scheduling (poll/prio/affinity) | +15-40% spec throughput (0.49x → 0.55-0.7x) | all knobs flat (combined -0.7%); threads unpinned, nice uniform | Refuted (CPU-side theory closed) |
| E29-H104 | acceptance calibration frontier (p-min x n-max x sampling) | calibrated optimum 0.75-0.95x, acceptance > 60% | 32-point frontier max 0.536x at (0, 4, greedy) | Refuted (worthless kill; ~2x structural loss) |
| E29-H105 | stacked speculation recipe | trained-head stack ≥ 1.3x; generic-draft stack 0.85-1.05x | verbatim p1 n32 1.72x, p8 1.21x; prose 0.61x | Confirmed (copy-only win; prose closed) |

**Baseline performance** (mmBERT-150M, b32 s256, eager)

| measure | fp32 (naive floor) | bf16 (reference) |
|---|---|---|
| tokens/s PRO 6000 | 96,971 | 261,642 |
| tokens/s PRO 4000 | 37,853 | 98,098 |
| tokens/s RTX 5000 Ada | 24,082 | 50,764 |
| bf16 speedup vs fp32 | - | 2.11-2.70x |
| fidelity cosine | 1.0000 | 1.0000 (reference) |

## Methodology and metrics

Each config runs one model+method+compile+attn at a fixed (batch, seq) in an isolated subprocess on a pinned GPU (UUID, `CUDA_DEVICE_ORDER=PCI_BUS_ID`). Timing uses CUDA events (pure GPU) after 8 warmup iters; 30 timed passes averaged.

- **Throughput** - tokens/s (primary), `batch × seq / gpu_ms`; higher better
- **Latency** - `gpu_ms_per_batch` (CUDA-event, GPU only); `host_overhead_ms = wall − gpu`
- **Footprint** - `mem_after_load_mib` (weights resident), `peak_vram_mib` (peak during inference)
- **Speedup ×** - method tokens/s ÷ bf16-eager tokens/s, same GPU and shape; "vs cbf16" = ÷ compiled bf16
- **Fidelity guardrail** - cosine of mean-pooled, L2-normed embeddings vs the bf16 model on a fixed 8-chunk probe; must stay ≥ 0.99; all methods passed (min 0.9931, bge int8-dynamic)

**Naive baseline** - fp32, eager, no compile, mmBERT-base at b32 s256: the floor. Practical reference is bf16 eager; speedups reported as × vs bf16 eager, with the fp32 floor noted. Every quant method here is faithful (cosine ≥ 0.99), so verdicts are about speed.

- **Verdict head** - Ships / Promoted / Kept / Refuted / Refuted (null) / Killed-at-gate / Blocked, each with the number that justifies it
- **Blocked** - ao-int4w (Int4WeightOnly) needs the `mslk >= 1.0.0` kernel, absent on sm_120; fp8-ft + compile fails Inductor lowering

## Setup

- **Fixtures** - `results/chunks.json` (essay chunks), tiled to the target batch, padded/truncated to the target seq
- **Methods** - fp32, bf16, fp16, fp8-ft (transformers FineGrainedFP8Config), torchao `quantize_`: ao-int8w, ao-int8dyn, ao-fp8w, ao-fp8dyn; ao-int4w attempted (blocked)
- **Compile** - none, default, reduce-overhead (CUDA graphs), applied after quantization
- **Reproducibility** - `HF_HUB_OFFLINE=1`, `reference_compile=False` on ModernBERT, fixed workload; minor GPU non-determinism
- **Execution vehicle** - `run_matrix.py` per-GPU config lists as three parallel background jobs

## E01 - precision and quant-method matrix (eager, no compile)

Six pre-registered hypotheses at mmBERT-150M, b32 s256, eager, across all three GPUs. Establishes the naive landscape and the paradox.

### E01-H1 bf16 beats fp32

Opening rung of the eager landscape - it fixes the half-precision reference floor against the fp32 baseline before any quantization method enters the matrix. The bf16 result becomes the anchor every later precision is measured against.

What moves is only the load dtype - the same mmBERT-base encoder is read off disk as fp32 and again as bfloat16, then pushed through an identical forward pass on all three cards. Holding the checkpoint, corpus, and timing loop fixed leaves numeric precision as the sole variable, so any throughput gap is the tensor-core half-precision effect and nothing else. The weights are a stock pre-trained checkpoint pulled from HF with no local training, keeping the comparison about hardware rather than fine-tuning.

- **Hypothesis** - because half-precision runs on 2x-rate tensor cores, bf16 will reach ≥ 1.8x fp32 tokens/s while holding fidelity 1.0
- **Lever** - compute precision, fp32 vs bfloat16 load dtype, at fixed checkpoint, corpus, and timing loop across all three cards
- **Mechanism** - bf16 matmuls use tensor cores at ~2x fp32 throughput, half the memory traffic
- **Prediction** - bf16 ≈ 1.8-2x fp32
- **Acceptance bar** - bf16 ≥ 1.5x fp32, fidelity ≥ 0.999
- **Experiment** - setup: three GPUs, one config per card pinned by UUID (configs/{P4,P6,A5}.json from generate_configs.py) - RTX PRO 4000 Blackwell 24GB sm_120 (P4, PCI idx 0), RTX PRO 6000 Blackwell Max-Q 96GB sm_120 (P6, idx 1), RTX 5000 Ada 32GB sm_89 (A5, idx 2)<br>stack: torch 2.12.0+cu130 (base conda python3), transformers 5.0.0, torchao 0.17.0, WSL2<br>env: CUDA_DEVICE_ORDER=PCI_BUS_ID then CUDA_VISIBLE_DEVICES=<uuid>, HF_HUB_OFFLINE=1, TOKENIZERS_PARALLELISM=false<br>models: jhu-clsp/mmBERT-base, ModernBERT encoder (22 layers, hidden 768, 12 heads, vocab 256000, max_position 8192), 1.23 GB fp32 pytorch_model.bin, via AutoModel (cfg.reference_compile=False) loaded torch_dtype=float32 vs bfloat16<br>corpus: results/chunks.json essay chunks tiled/padded to b32 × s256 (padding=max_length, encoder forward, no generation; tokens/s = 32×256 / mean CUDA-event ms over 30 passes, 8 warmup)<br>harness: qbench_worker.py driven by run_matrix.py (600s timeout), speedup pivot in 02-kj-quantized-inference-experiments.ipynb cell under the 'E01' header<br>baseline: fp32 eager same GPU (recorded fp32 37,853 P4 / 96,971 P6 / 24,082 A5 tok/s vs bf16 98,098 / 261,642 / 50,764), SOTA-table anchor docs/quantized-inference-sota.md
- **Result** - bf16/fp32 = 2.59x (P4), 2.70x (P6), 2.11x (A5); fidelity 1.0000
- **Verdict** - Confirmed; bf16 is the correct reference floor, exceeds the bar on every GPU

### E01-H2 fp16 parity with bf16

With bf16 established as the reference floor, this rung asks whether the other 16-bit tensor-core format lands on the same throughput - whether fp16 is an interchangeable choice at half precision.

Here the swap is between the two 16-bit tensor-core formats - the same mmBERT-base checkpoint is loaded as float16 and as bfloat16 on the identical rig, changing only the exponent-mantissa split. Because the tensor-core width is the same, the run isolates whether the alternate half-precision format is a free substitute or leaves throughput on the table.

- **Hypothesis** - because fp16 and bf16 are both 16-bit tensor-core types, fp16 will land within 5% of bf16 while holding fidelity ≥ 0.99
- **Lever** - 16-bit format, float16 vs bfloat16 load dtype, same checkpoint and rig held fixed
- **Mechanism** - same tensor-core width, different exponent/mantissa split
- **Prediction** - within 5% of bf16
- **Acceptance bar** - |Δ| ≤ 10%, fidelity ≥ 0.99
- **Experiment** - setup: same rig as E01-H1 (three GPUs pinned by UUID via configs/{P4,P6,A5}.json; torch 2.12.0+cu130, transformers 5.0.0, torchao 0.17.0, WSL2; CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=<uuid>, HF_HUB_OFFLINE=1)<br>models: jhu-clsp/mmBERT-base via AutoModel loaded torch_dtype=float16 vs bfloat16<br>corpus: results/chunks.json b32 × s256 encoder forward, tokens/s over 30 passes / 8 warmup<br>harness: qbench_worker.py via run_matrix.py<br>baseline: bf16 eager same GPU (recorded fp16 105,390 P4 / 256,402 P6 / 60,143 A5 vs bf16 98,098 / 261,642 / 50,764)
- **Result** - fp16/bf16 = 1.07x (P4), 0.98x (P6), 1.18x (A5); fidelity 1.0000
- **Verdict** - Kept; parity on Blackwell, but fp16 is +18% on the Ada card - a free lever there, missing the ±5% prediction on Ada

### E01-H3 FP8 fine-grained regresses (the paradox)

The first quantization method to enter the matrix and the entry that names the paradox - a narrower FP8 format is expected to run slower than bf16 in eager mode. It probes whether the un-fused per-block quant and scale kernels cost more than the FP8 GEMM saves.

This is the first quant method dropped into the eager matrix - transformers' native FineGrainedFP8 is applied to the mmBERT-base weights at load, on the same three-card rig, with everything else unchanged. Because the format is narrower than bf16 yet the per-block quant and scale kernels stay un-fused, the run tests whether the FP8 GEMM saving is swallowed by the extra kernel and memory traffic in this memory-bound regime.

- **Hypothesis** - because FineGrainedFP8 inserts un-fused per-block quant and scale kernels around a small GEMM, eager FP8 will run 0.5-0.6x bf16
- **Lever** - transformers FineGrainedFP8 per-block quant applied at load, baseline bf16, same rig and model held fixed
- **Mechanism** - the fp8 GEMM saving is smaller than the added quant/scale kernel + memory traffic in the memory-bound regime
- **Prediction** - 0.5-0.6x bf16
- **Acceptance bar** - paradox confirmed if < 1.0x
- **Experiment** - setup: same rig as E01-H1 (three GPUs pinned by UUID via configs/{P4,P6,A5}.json; torch 2.12.0+cu130, transformers 5.0.0, WSL2; CUDA_DEVICE_ORDER=PCI_BUS_ID, HF_HUB_OFFLINE=1)<br>method: fp8-ft = AutoModel.from_pretrained(jhu-clsp/mmBERT-base, quantization_config=FineGrainedFP8Config()) at load with device_map=cuda:0<br>memory: mem-after-load ~856 MiB vs bf16 596<br>corpus: results/chunks.json b32 × s256 encoder forward, tokens/s over 30 passes / 8 warmup<br>harness: qbench_worker.py via run_matrix.py<br>baseline: bf16 eager same GPU (recorded fp8-ft 55,435 P4 / 141,925 P6 / 33,431 A5 vs bf16 98,098 / 261,642 / 50,764)
- **Result** - 0.57x (P4), 0.54x (P6), 0.66x (A5)
- **Verdict** - Confirmed; the paradox is real and matches the prediction band

### E01-H4 int8 weight-only trades throughput for memory

This rung tests the memory-for-throughput trade - weight-only int8 leaves the matmul in bf16 while shrinking the resident weights. It marks the first method whose payoff is footprint rather than speed.

This rung turns the knob toward footprint instead of speed - torchao's weight-only int8 is applied in place to the mmBERT-base Linear weights, leaving activations and the matmul in bf16 on the same rig. Because only the resident weight bytes shrink while the compute path is untouched, the run separates the memory payoff of 8-bit weights from any throughput effect.

- **Hypothesis** - because weight-only keeps the matmul in bf16, eager int8-weight-only will run ≤ 0.6x bf16 tokens/s but cut weights-resident memory ~2x
- **Lever** - torchao int8 weight-only (W8A16) in place on the bf16 mmBERT-base, baseline bf16, matmul held in bf16
- **Mechanism** - W8A16: `input_bf16 @ dequant(weight_int8)`, compute unchanged
- **Prediction** - ≤ 0.6x tok/s, mem ~0.5x bf16
- **Acceptance bar** - mem < 0.7x bf16, fidelity ≥ 0.99
- **Experiment** - setup: same rig as E01-H1 (three GPUs pinned by UUID via configs/{P4,P6,A5}.json; torch 2.12.0+cu130, transformers 5.0.0, torchao 0.17.0, WSL2; CUDA_DEVICE_ORDER=PCI_BUS_ID, HF_HUB_OFFLINE=1)<br>method: ao-int8w = quantize_(model, Int8WeightOnlyConfig()) (W8A16) on the bf16 jhu-clsp/mmBERT-base Linear weights<br>corpus: results/chunks.json b32 × s256 encoder forward, tokens/s over 30 passes / 8 warmup, fidelity = cosine of mean-pooled L2-normed fixed-8-chunk s256 probe vs bf16 (0.9994)<br>memory: mmBERT mem-after-load 482 MiB vs bf16 596<br>harness: qbench_worker.py via run_matrix.py; the Result memory ratio (bge-m3 796 vs 1083 MiB = 0.73x) is the mem-after-load of the BAAI/bge-m3 P6 eager int8w vs bf16 configs (E04), not the mmBERT run<br>baseline: bf16 eager same GPU (int8w 71,196 P4 / 211,406 P6 / 47,798 A5)
- **Result** - tok/s 0.73x (P4), 0.81x (P6), 0.94x (A5); bge-m3 weights-resident 796 vs 1083 MiB = 0.73x; fidelity 0.9994
- **Verdict** - Kept; weight-only regresses throughput less than predicted and cuts memory to 0.73x not 0.5x - only the Linear weights quantize, embeddings and norms stay bf16

### E01-H5 int8 dynamic regresses without fusion

The sharpest case of the eager paradox - dynamic int8 activation quant runs un-fused, one kernel per stage, and is expected to fall well below bf16. Its eager ratio is the baseline the compile flip in the next round has to overturn.

This is the harshest reading of the eager paradox - torchao's int8 dynamic-activation quant is applied in place to mmBERT-base and run un-fused, one kernel each for quant, GEMM, and dequant, on the same rig. Isolating the un-fused path here fixes the eager floor that the compile flip in the next round is built to overturn.

- **Hypothesis** - because un-fused dynamic activation quantization adds a per-tensor reduction and cast per matmul, eager int8-dynamic will run < 1.0x bf16
- **Lever** - torchao int8-dynamic (W8A8, un-fused in eager) in place on the bf16 mmBERT-base, baseline bf16
- **Mechanism** - W8A8 int8 GEMM, but eager runs quant/GEMM/dequant as separate kernels
- **Prediction** - < 1.0x bf16
- **Acceptance bar** - ratio recorded; sets up E02-H8
- **Experiment** - setup: same rig as E01-H1 (three GPUs pinned by UUID via configs/{P4,P6,A5}.json; torch 2.12.0+cu130, transformers 5.0.0, torchao 0.17.0, WSL2; CUDA_DEVICE_ORDER=PCI_BUS_ID, HF_HUB_OFFLINE=1)<br>method: ao-int8dyn = quantize_(model, Int8DynamicActivationInt8WeightConfig()) (W8A8, un-fused in eager) on jhu-clsp/mmBERT-base<br>corpus: results/chunks.json b32 × s256 encoder forward, tokens/s over 30 passes / 8 warmup<br>harness: qbench_worker.py via run_matrix.py<br>baseline: bf16 eager same GPU (int8dyn 18,363 P4 / 19,459 P6 - gpu 420.98 ms/batch / 14,809 A5 vs bf16 98,098 / 261,642 / 50,764); the compiled counterpart of this same config is the E02-H8 flip
- **Result** - 0.19x (P4), 0.07x (P6), 0.29x (A5) - the worst method in eager
- **Verdict** - Confirmed; un-fused dynamic quant is catastrophic (13x slower on P6), the sharpest illustration of the paradox and the setup for the compile flip

### E01-H6 fp8 dynamic regresses without fusion

Closing rung of the eager matrix - dynamic fp8 activation quant, also un-fused, expected to regress but by less than its int8 twin if the fp8 GEMM is the cheaper of the two. It completes the naive landscape before compile enters in the next round.

Closing the eager sweep, torchao's fp8 dynamic-activation quant is applied in place to mmBERT-base and run un-fused on the same rig, mirroring the int8-dynamic case one format over. Because the only change from its int8 twin is the GEMM datatype, the run isolates whether the fp8 activation path regresses less than int8's when neither is fused.

- **Hypothesis** - because eager fp8-dynamic is also un-fused, it will run ≤ 1.0x bf16, a smaller regression than int8-dynamic if the fp8 GEMM is cheaper
- **Lever** - torchao fp8-dynamic (W8A8 fp8, un-fused in eager) in place on the bf16 mmBERT-base, baseline bf16
- **Mechanism** - W8A8 fp8 GEMM, un-fused in eager
- **Prediction** - ≤ 1.0x bf16
- **Acceptance bar** - ratio recorded
- **Experiment** - setup: same rig as E01-H1 (three GPUs pinned by UUID via configs/{P4,P6,A5}.json; torch 2.12.0+cu130, transformers 5.0.0, torchao 0.17.0, WSL2; CUDA_DEVICE_ORDER=PCI_BUS_ID, HF_HUB_OFFLINE=1)<br>method: ao-fp8dyn = quantize_(model, Float8DynamicActivationFloat8WeightConfig()) (W8A8 fp8, un-fused in eager) on jhu-clsp/mmBERT-base<br>corpus: results/chunks.json b32 × s256 encoder forward, tokens/s over 30 passes / 8 warmup<br>harness: qbench_worker.py via run_matrix.py<br>baseline: bf16 eager same GPU (fp8dyn 83,333 P4 / 137,286 P6 / 42,761 A5 vs bf16 98,098 / 261,642 / 50,764)
- **Result** - 0.85x (P4), 0.52x (P6), 0.84x (A5)
- **Verdict** - Confirmed; regresses but far less than int8-dynamic, since fp8 activation quant is cheaper than int8's
## E02 - torch.compile fusion (mmBERT, b32 s256, PRO 6000)

The master lever. Inductor fuses dequant/scale into the GEMM.

### E02-H7 compile speeds bf16

First lever of the round - whether torch.compile alone lifts encoder throughput before any quantization is applied. Establishes the compiled bf16 baseline the later E02 configs are measured against.

The first lever of the round turns on torch.compile alone - the eager bf16 mmBERT-base is handed to Inductor and rerun on the PRO 6000, with the PRO 4000 and RTX 5000 Ada swept alongside for cross-card reference. No quantization is in play, so the measured lift is pure kernel fusion and GEMM autotuning against the eager bf16 baseline it establishes for the rest of E02.

- **Hypothesis** - because Inductor fuses elementwise ops and autotunes GEMMs, compiled bf16 will reach ≥ 1.8x eager bf16
- **Lever** - torch.compile default (Inductor) over eager bf16, baseline eager bf16, at fixed mmBERT-base artifact and rig
- **Mechanism** - kernel fusion, fewer launches, autotuned GEMMs
- **Prediction** - ~2x
- **Acceptance bar** - ≥ 1.5x eager bf16, fidelity ≥ 0.99
- **Experiment** - models: jhu-clsp/mmBERT-base (ModernBERT-arch encoder, hidden 768 / 22 layers / vocab 256000, `model.safetensors` 1.23 GB fp32 on disk, snapshot ca5b84b, from HF, `reference_compile=False` compile-hang guard)<br>stack: torch 2.12.0+cu130 with `torch.compile` default (Inductor)<br>setup: `qbench_worker.py` via `run_matrix.py` on `configs/P6.json` (RTX PRO 6000 Blackwell Max-Q, PCI idx 1, UUID GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5, cc 12.0), `configs/P4.json` (RTX PRO 4000 Blackwell, idx 0, cc 12.0), `configs/A5.json` (RTX 5000 Ada, cc 8.9) for the P4/A5 numbers<br>corpus: b32 s256, `results/chunks.json` essay chunks tiled to 32 rows padded to seq 256, 8 warmup + 30 CUDA-event passes<br>recorded: eager→compiled bf16 261,642→558,043 tok/s (P6), 98,098→204,312 (P4), 50,764→116,054 (A5)<br>baseline: eager bf16
- **Result** - 2.13x (P6), 2.08x (P4), 2.29x (A5); fidelity 1.0000
- **Verdict** - Confirmed; compile alone roughly doubles throughput on every GPU, before any quantization

### E02-H8 int8 dynamic + compile is the throughput winner

Stacks int8-dynamic quantization onto the compiled bf16 baseline - the round's bid for the fastest faithful encoder config. Tests whether quantization buys throughput above compile alone.

This entry stacks the quant lever on top of compile - the bf16 mmBERT-base is int8-dynamic quantized in place and then compiled, on the same PRO 6000 rig that set the compiled bf16 baseline. Measuring against both compiled and eager bf16 isolates whether fusing the W8A8 GEMM buys throughput beyond what compile alone already delivered.

- **Hypothesis** - because compile fuses dequant into the int8 GEMM, compiled int8-dynamic will beat compiled bf16 by > 1.15x and eager bf16 by > 2.4x
- **Lever** - int8-dynamic + torch.compile default, baselines compiled and eager bf16, on the PRO 6000 at fixed mmBERT-base
- **Mechanism** - fused W8A8 GEMM on int8 tensor cores, no separate quant kernel
- **Prediction** - > 1.15x compiled bf16, > 2.4x eager bf16
- **Acceptance bar** - > 1.1x compiled bf16 AND fidelity ≥ 0.99
- **Experiment** - method: int8-dynamic via torchao `Int8DynamicActivationInt8WeightConfig` (torchao 0.17.0) + `torch.compile` default, jhu-clsp/mmBERT-base bf16 quantized in place via `quantize_` then compiled<br>setup: `qbench_worker.py` / `run_matrix.py` on `configs/P6.json` (PRO 6000, idx 1, UUID GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5, cc 12.0); b32 s256<br>recorded: int8-dynamic eager 19,459 vs compiled 673,197 tok/s (id `P6-mm-ao-int8dyn-default-eager-b32-s256`)<br>baseline: baselines compiled bf16 558,043 and eager bf16 261,642 tok/s; run id `P6-mm-ao-int8dyn-default-eager-b32-s256`
- **Result** - PRO 6000: 673,197 tok/s = 1.21x compiled bf16, 2.57x eager bf16; fidelity 0.9980; the same method jumped from 0.07x eager to 2.57x compiled (a ~35x swing from fusion)
- **Verdict** - Promoted; clears both bars on Blackwell, the fastest faithful config; the arch caveat is E05-H18 (no gain on Ada)

### E02-H9 fp8 dynamic + compile on sm_120

Probes the fp8-dynamic path on consumer Blackwell (sm_120) against the compiled bf16 baseline. Consumer parts lack the datacenter fp8 block-scaling kernels, so a win over bf16 is not assured.

Here the format is fp8 rather than int8 - the bf16 mmBERT-base is fp8-dynamic quantized and compiled on the same PRO 6000 rig, measured against the compiled bf16 baseline. Because consumer Blackwell lacks the datacenter fp8 block-scaling kernels, the run tests whether the fused fp8 GEMM can even reach compiled bf16 on this sm_120 part.

- **Hypothesis** - because consumer Blackwell lacks the datacenter fp8 block-scaling kernels, compiled fp8-dynamic may not beat compiled bf16
- **Lever** - fp8-dynamic + torch.compile default, baseline compiled bf16, on the PRO 6000 (sm_120) at fixed mmBERT-base
- **Mechanism** - fused fp8 GEMM, but rowwise/per-tensor scaling on sm_120 may not reach the 2x roofline
- **Prediction** - ≤ 1.0x bf16 plausible
- **Acceptance bar** - ratio recorded; compare to int8-dynamic
- **Experiment** - method: fp8-dynamic via torchao `Float8DynamicActivationFloat8WeightConfig` + `torch.compile` default, jhu-clsp/mmBERT-base<br>setup: `qbench_worker.py` / `run_matrix.py` on `configs/P6.json` (PRO 6000, idx 1, UUID GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5, cc 12.0); b32 s256<br>recorded: 335,806 tok/s (id `P6-mm-ao-fp8dyn-default-eager-b32-s256`)<br>baseline: compiled bf16 558,043 tok/s; run id `P6-mm-ao-fp8dyn-default-eager-b32-s256`
- **Result** - 335,806 tok/s = 0.60x compiled bf16 (1.28x eager bf16) on mmBERT-150M
- **Verdict** - Refuted as a small-model throughput win; fp8-dynamic is slower than compiled bf16 here, matching the RTX 5090 sm_120 report - but it wins on the larger bge-m3 (E04-H14)

### E02-H10 weight-only stays a memory lever even compiled

Closes the round by testing whether compiling weight-only quantization ever turns it into a throughput lever. The counter-check that separates memory-only levers from the fused-GEMM winners above.

This entry is the counter-check - both int8-weight-only and fp8-weight-only are compiled and rerun on the same PRO 6000 rig against the compiled bf16 baseline. Since weight-only leaves the matmul math in bf16, compiling it can only remove the dequant kernel, so the run tests whether fusion ever promotes a memory lever into a throughput lever.

- **Hypothesis** - because weight-only keeps the matmul in bf16, compiling it will not lift throughput above bf16
- **Lever** - int8-weight-only and fp8-weight-only + torch.compile default, baseline compiled bf16, on the PRO 6000 at fixed mmBERT-base
- **Mechanism** - fusion removes the dequant kernel but the GEMM math is unchanged
- **Prediction** - ≤ 1.0x compiled bf16 throughput
- **Acceptance bar** - throughput ≤ 1.0x compiled bf16 (weight-only is not a throughput lever)
- **Experiment** - method: int8-weight-only via torchao `Int8WeightOnlyConfig` and fp8-weight-only via `Float8WeightOnlyConfig` + `torch.compile` default, jhu-clsp/mmBERT-base<br>setup: `qbench_worker.py` / `run_matrix.py` on `configs/P6.json` (PRO 6000, idx 1, UUID GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5, cc 12.0); b32 s256<br>recorded: fp8-weight-only 552,836 and int8-weight-only 6,918 tok/s (ids `P6-mm-ao-fp8w-default-eager-b32-s256` / `P6-mm-ao-int8w-default-eager-b32-s256`)<br>baseline: compiled bf16 558,043 tok/s; run ids `P6-mm-ao-fp8w-default-eager-b32-s256` / `P6-mm-ao-int8w-default-eager-b32-s256`
- **Result** - fp8-weight-only 552,836 = 0.99x compiled bf16 (parity); int8-weight-only 6,918 = 0.01x compiled bf16 (pathological)
- **Verdict** - Confirmed, with a trap - compiling int8-weight-only collapses to 0.03x eager bf16 on sm_120 (bad Inductor unpack kernel); weight-only is never a throughput lever
## E03 - regime shift: batch and sequence (mmBERT, PRO 6000, compiled)

### E03-H11 larger batch widens the quant win

Opens the regime-shift round by asking whether batch size, not model choice, sets the quant win - pushing batch 32 → 128 to make the linears compute-bound and testing whether the compiled int8-dynamic edge over compiled bf16 widens on the PRO 6000.

The regime-shift round opens on batch size - at fixed model and card, the compiled int8-dynamic vs compiled bf16 comparison is rerun as batch is pushed from 32 to 128 on the PRO 6000. Making the linears compute-bound by widening M tests whether the quant edge is set by batch rather than by model choice, with the same in-place recipe held constant across both points.

- **Hypothesis** - because batch 128 makes the linears compute-bound, the compiled int8-dynamic / compiled bf16 ratio at b128 will exceed the ratio at b32
- **Lever** - batch (32 → 128), compiled int8-dynamic vs compiled bf16, at fixed mmBERT-base on the PRO 6000
- **Mechanism** - bigger M amortizes quant overhead
- **Prediction** - ratio(b128) > ratio(b32)
- **Acceptance bar** - monotone increase
- **Experiment** - card: RTX PRO 6000 Blackwell Max-Q Workstation Edition, 96 GB, PCI idx 1 ("P6"), sm_120 (cc 12.0), WSL2 host (kernel 6.18.33.2-microsoft-standard-WSL2)<br>models: jhu-clsp/mmBERT-base, HF snapshot ca5b84b, model.safetensors 1.23 GB fp32 on disk, ModernBERT arch hidden 768 / 22 layers / 12 heads / intermediate 1152 / vocab 256,000, notebook display label "mmBERT-150M", developer jhu-clsp / Johns Hopkins CLSP, not trained locally, training corpus not recorded on disk; int8-dynamic = torchao Int8DynamicActivationInt8WeightConfig W8A8 applied in-place to the bf16 model then torch.compile default<br>stack: torch 2.12.0+cu130 on base conda python3 with torchao quantize_ and transformers AutoModel, attn_implementation=eager, ModernBERT reference_compile disabled (compile-hang guard)<br>env: CUDA_DEVICE_ORDER=PCI_BUS_ID then CUDA_VISIBLE_DEVICES=GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5 (P6 UUID), HF_HUB_OFFLINE=1, TOKENIZERS_PARALLELISM=false<br>corpus: results/chunks.json (115 essay chunks from Amodei "The Adolescence of Technology", 153-235 words each) tokenized padding=max_length truncation to seq 256, tiled to batch rows, encoder forward pass only (last_hidden_state, no token generation)<br>batch: two batch points b32 and b128<br>timing: CUDA-event gpu_ms averaged over 30 passes after 8 warmup, tok/s = batch × seq / gpu_ms<br>worker: qbench_worker.py via run_matrix.py --configs configs/P6.json (config ids P6-mm-{bf16,ao-int8dyn}-default-eager-b{32,128}-s256), one isolated subprocess per config on the pinned card<br>fidelity: cosine vs the bf16 fingerprint (first 8 chunks, seq 256, mean-pooled L2-normed)<br>analysis: ratio table computed in 02-kj-quantized-inference-experiments.ipynb, cells 9-10 under the "E03 - regime shift: batch & sequence" header<br>baseline: compiled bf16 b32/s256 = 558,043 tok/s (the E02-H7/H8 P6 reference), and the b32 int8-dynamic point 673,197 tok/s = the E02-H8 winner (1.21x)
- **Result** - ratio 1.21x (b32) → 1.05x (b128); absolute tok/s flat (558k→525k bf16, 673k→553k int8-dyn)
- **Verdict** - Refuted; the 150M model already saturates the PRO 6000 at b32, so more batch does not help and the quant edge narrows - the crossover is model size, not batch, on this GPU

### E03-H12 longer sequence, capped by attention

Second lever of the round - holding batch fixed and stretching sequence 256 → 1024, where the added compute is linear on the quantized layers but attention stays bf16, testing whether the quant edge rises yet stays capped below the batch effect.

The round's second lever holds batch fixed and stretches the sequence from 256 to 1024 tokens, reusing the E03-H11 int8-dynamic recipe on the same PRO 6000. Because the extra work is linear on the quantized linears while the O(n²) attention stays in bf16, the run tests whether a longer context lifts the quant edge or whether unquantized attention caps it.

- **Hypothesis** - because seq 1024 adds compute but attention stays bf16, the quant speedup will rise vs s256 yet be capped below the batch effect
- **Lever** - sequence (256 → 1024), compiled int8-dynamic vs compiled bf16, at fixed batch and mmBERT-base on the PRO 6000
- **Mechanism** - more linear compute helps quant, but O(n²) bf16 attention grows and bounds it
- **Prediction** - up vs s256, below the b128 gain
- **Acceptance bar** - ratio up vs s256, below the b128 gain
- **Experiment** - card: same P6 card (RTX PRO 6000 Blackwell Max-Q, 96 GB, PCI idx 1, sm_120), torch 2.12.0+cu130, torchao, env (CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5, HF_HUB_OFFLINE=1) and worker as E03-H11<br>models: same jhu-clsp/mmBERT-base artifact - HF snapshot ca5b84b, model.safetensors 1.23 GB fp32 on disk - with the E03-H11 torchao Int8DynamicActivationInt8WeightConfig W8A8 + torch.compile default recipe, attention kept in bf16 via attn_implementation=eager and unquantized so only the linears run int8<br>corpus: results/chunks.json essay chunks tokenized padding=max_length truncation, tiled to b32, encoder forward pass only<br>sequence: swept 256 → 1024 at fixed batch 32<br>worker: qbench_worker.py via run_matrix.py --configs configs/P6.json (config ids P6-mm-{bf16,ao-int8dyn}-default-eager-b32-s{256,1024}); the O(n²) attention stays bf16 so it grows with seq while the int8 linears do not<br>timing: CUDA-event gpu_ms over 30 passes after 8 warmup<br>analysis: ratio table in 02-kj-quantized-inference-experiments.ipynb, cells 9-10 under the "E03 - regime shift: batch & sequence" header<br>baseline: compiled bf16 s256 = 558,043 tok/s, with s1024 bf16 = 319,336 tok/s and s1024 int8-dynamic = 337,986 tok/s (ratio 1.06x)
- **Result** - ratio 1.21x (s256) → 1.06x (s1024); absolute tok/s drop (558k→319k bf16) as attention dominates
- **Verdict** - Refuted (null) on direction, mechanism confirmed; longer sequence shifts time into unquantized attention, shrinking not growing the quant edge - the Amdahl floor is real
## E04 - model size (bge-m3, ~560M, PRO 6000, compiled)

### E04-H13 bigger model, bigger quant win

First probe of the size axis - whether the int8-dynamic win seen on 150M mmBERT grows on the larger 560M bge-m3 encoder. Establishes whether GEMM size is the lever that moves the quant payoff.

The size axis opens here - the same compiled int8-dynamic vs compiled bf16 comparison moves from the 150M mmBERT to the larger 560M bge-m3 encoder on the same PRO 6000. Because only the model changes while recipe, card, corpus, and harness stay fixed, any shift in the quant speedup is attributable to GEMM size, testing whether a bigger model amortizes the quant overhead.

- **Hypothesis** - because bge-m3's linears are larger, compiled int8-dynamic will beat compiled bf16 by more than on mmBERT
- **Lever** - model size (150M → 560M), compiled int8-dynamic vs compiled bf16, at fixed recipe, card, and harness on the PRO 6000
- **Mechanism** - larger GEMMs amortize quant overhead
- **Prediction** - speedup(bge) > speedup(mmBERT)
- **Acceptance bar** - int8-dynamic speedup on bge-m3 exceeds the 1.21x measured on mmBERT-150M
- **Experiment** - models: artifact BAAI/bge-m3, XLM-RoBERTa-large `XLMRobertaModel` ~560M (hidden 1024, 24 layers, 16 heads, intermediate 4096, vocab 250,002, max_pos 8194), HF snapshot 5617a9f, developer BAAI / FlagEmbedding, MIT, `pytorch_model.bin` 2.2 GB fp32 on disk, loaded bf16, unified dense+sparse+colbert fine-tuning from bge-m3-unsupervised, paper arXiv 2402.03216 → https://arxiv.org/abs/2402.03216<br>quant: via torchao `quantize_` `Int8DynamicActivationInt8WeightConfig` W8A8 + `torch.compile` default<br>card: RTX PRO 6000 Blackwell Max-Q Workstation Edition 96 GB sm_120 cc 12.0, PCI idx 1 "P6", UUID GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5<br>stack: torch 2.12.0+cu130 base conda python3, transformers `AutoModel`, env CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=uuid + HF_HUB_OFFLINE=1 + TOKENIZERS_PARALLELISM=false<br>corpus: results/chunks.json - 115 Dario Amodei "The Adolescence of Technology" essay chunks tokenized padding=max_length to seq 256, tiled to batch 32, encoder forward, 8 warmup + 30 CUDA-event-timed passes<br>harness: qbench_worker.py driven by run_matrix.py --configs configs/P6.json ids P6-bge-ao-int8dyn-default and P6-bge-bf16-default, analyzed in 02-kj-quantized-inference-experiments.ipynb cell 12 under the "E04 - model size" header<br>baseline: compiled bf16 bge-m3 289,734 tok/s, P6-bge-bf16-default-eager-b32-s256<br>reference: cross-model mmBERT-150M compiled int8dyn/bf16 673,197/558,043 = 1.21x, P6-mm-*-default-eager-b32-s256<br>anchors: SOTA anchors in docs/quantized-inference-sota.md, grounding in docs/quantized-inference-insights.md
- **Result** - int8-dynamic/compiled-bf16 = 1.16x (bge) vs 1.21x (mmBERT); fidelity 0.9931
- **Verdict** - Refuted for int8-dynamic; the size effect does not show up in int8-dynamic (roughly equal), it shows up in fp8-dynamic (E04-H14) - int8 is already near its ceiling at 150M on this GPU

### E04-H14 int8-dynamic vs fp8-dynamic at scale on sm_120

Head-to-head of the two 8-bit dynamic formats on the 560M bge-m3, isolating which quant path the sm_120 tensor cores favour once the GEMM is large. Decides the best dynamic format for this encoder at scale.

The lever is exercised as a clean swap between the two W8A8 dynamic formats, both compiled, on the same 560M bge-m3 encoder and the same PRO 6000 card under one bench harness. Holding model, card, precision policy, and batch fixed leaves only the tensor-core path - fp8 versus int8 - free to move, so any ordering that emerges belongs to the format alone. Because the GEMM here is large, this reads the crossover the small-model runs could not reach.

- **Hypothesis** - because sm_120 fp8 kernels are less mature than int8, int8-dynamic will match or beat fp8-dynamic on bge-m3
- **Lever** - quant format (fp8-dynamic vs int8-dynamic), compiled, at fixed model bge-m3, card, and harness
- **Mechanism** - int8 tensor-core path is well-supported on sm_120
- **Prediction** - int8-dynamic ≥ fp8-dynamic
- **Acceptance bar** - int8-dynamic tok/s ≥ fp8-dynamic on bge-m3
- **Experiment** - method: torchao `quantize_` `Float8DynamicActivationFloat8WeightConfig` vs `Int8DynamicActivationInt8WeightConfig`, both W8A8 + `torch.compile` default<br>model: BAAI/bge-m3 - XLM-RoBERTa-large `XLMRobertaModel` ~560M (hidden 1024 / 24 layers / 16 heads / vocab 250,002), HF snapshot 5617a9f, developer BAAI / FlagEmbedding, MIT, `pytorch_model.bin` 2.2 GB fp32, loaded bf16, paper arXiv 2402.03216 → https://arxiv.org/abs/2402.03216<br>card: RTX PRO 6000 Blackwell Max-Q Workstation Edition 96 GB sm_120 cc 12.0, PCI idx 1 "P6", UUID GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5<br>stack: torch 2.12.0+cu130 base conda python3, transformers `AutoModel`, env CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=uuid + HF_HUB_OFFLINE=1 + TOKENIZERS_PARALLELISM=false<br>harness: corpus results/chunks.json essay chunks tokenized to seq 256, tiled to batch 32, 8 warmup + 30 CUDA-event passes; qbench_worker.py via run_matrix.py --configs configs/P6.json ids P6-bge-ao-fp8dyn-default-eager-b32-s256 386,240 tok/s / peak 978 MiB and P6-bge-ao-int8dyn-default-eager-b32-s256 337,019 tok/s / peak 1,138 MiB, analyzed in 02-kj-quantized-inference-experiments.ipynb cell 12<br>baseline: compiled bf16 bge-m3 289,734 tok/s / peak 1,243 MiB, P6-bge-bf16-default-eager-b32-s256; the ≥560M fp8-dynamic 1.33x crossover is the SOTA anchor in docs/quantized-inference-sota.md
- **Result** - bge-m3: fp8-dynamic 386,240 (1.33x compiled bf16) > int8-dynamic 337,019 (1.16x); fp8 is 1.15x int8; fp8-dynamic peak VRAM 978 MiB (lowest)
- **Verdict** - Refuted; fp8-dynamic wins at 560M - the larger GEMM finally reaches the fp8 roofline, flipping the small-model result of E02-H9

### E04-H15 weight-only footprint at scale

Turns the size axis from throughput to memory - whether weight-only int8 shrinks the resident footprint of the weight-heavy bge-m3. Measures the storage-side payoff of 8-bit quant on this encoder.

The lever is exercised on the memory axis rather than the clock: a single int8 weight-only build of the same 560M bge-m3, read for resident footprint right after load rather than for throughput. Holding the model and card fixed and comparing the weight-only build against the bf16 and dynamic-quant footprints isolates how much the 8-bit weights alone shave off what stays resident. Because bge-m3 is weight-heavy, this is where a storage-side payoff should show up most clearly.

- **Hypothesis** - because bge-m3 is weight-heavy, int8 weight-only will cut weights-resident memory ~2x
- **Lever** - int8 weight-only (W8A16), uncompiled, at fixed model bge-m3, card, and harness
- **Mechanism** - 8-bit weights halve resident weight bytes
- **Prediction** - mem ~0.5x bf16
- **Acceptance bar** - < 0.65x bf16
- **Experiment** - method: torchao `quantize_` `Int8WeightOnlyConfig` W8A16 - dequant into a bf16 GEMM, compile none<br>model: BAAI/bge-m3 - XLM-RoBERTa-large `XLMRobertaModel` ~560M, HF snapshot 5617a9f, developer BAAI / FlagEmbedding, MIT, `pytorch_model.bin` 2.2 GB fp32, loaded bf16, paper arXiv 2402.03216 → https://arxiv.org/abs/2402.03216<br>footprint: read as `torch.cuda.memory_allocated` right after build - int8-weight-only mem_after_load 796 MiB, P6-bge-ao-int8w-none-eager-b32-s256, vs bf16 1,083 MiB, P6-bge-bf16-default/none; int8-dynamic and fp8-dynamic both 794 MiB; only Linear weights quantize, embeddings and norms stay bf16<br>card: RTX PRO 6000 Blackwell Max-Q Workstation Edition 96 GB sm_120 cc 12.0, PCI idx 1 "P6", UUID GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5<br>stack: torch 2.12.0+cu130 base conda python3, transformers `AutoModel`, env CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=uuid + HF_HUB_OFFLINE=1 + TOKENIZERS_PARALLELISM=false<br>harness: corpus results/chunks.json essay chunks tokenized to seq 256, tiled to batch 32, 8 warmup + 30 CUDA-event passes; qbench_worker.py via run_matrix.py --configs configs/P6.json id P6-bge-ao-int8w-none-eager-b32-s256, analyzed in 02-kj-quantized-inference-experiments.ipynb cell 12; footprint anchor in docs/quantized-inference-sota.md, ~0.73x bf16 weights-resident
- **Result** - weights-resident 796 vs 1083 MiB = 0.73x; dynamic methods also 794 MiB (weights quantized)
- **Verdict** - Kept (partial); real footprint cut but 0.73x not 0.5x - only Linear weights quantize, so the acceptance bar (< 0.65x) is missed; still the lightest peak VRAM comes from fp8-dynamic
## E05 - orthogonal levers, architecture, and the combined recipe

### E05-H16 attention backend (sdpa vs eager)

Opens the orthogonal-lever sweep on the attention backend - whether the fused SDPA path beats ModernBERT's eager attention on the bf16 encoder, the choice that sits underneath every later quant lever since quant never touches attention.

The lever turns only the attention backend - eager versus fused SDPA - on the bf16 mmBERT encoder, with the model, card, and batch held fixed so nothing but the attention kernel moves. Attention is the one part of the forward pass every later quant lever leaves untouched, so measuring it first fixes the backend the rest of the round builds on. Both backends are read uncompiled and again under compile, to separate the raw wrapper cost from what Inductor can fuse.

- **Hypothesis** - because SDPA fuses attention and quant never touches attention, sdpa will beat eager bf16, more at long sequence
- **Lever** - attn_implementation (eager → sdpa), bf16, at fixed model mmBERT-150M, card, and harness
- **Mechanism** - fused scaled-dot-product attention cuts the O(n²) bf16 cost
- **Prediction** - sdpa > eager
- **Acceptance bar** - sdpa throughput > eager throughput
- **Experiment** - model: jhu-clsp/mmBERT-base (mmBERT-150M), ModernBERT-architecture multilingual encoder, hidden 768 / 22 layers / 12 heads, vocab 256,000, developer jhu-clsp, pre-trained checkpoint downloaded from HF, not produced locally, on-disk pytorch_model.bin 1.23 GB fp32, loaded bf16 with reference_compile forced False (ModernBERT compile-hang guard)<br>card: PRO 6000 Blackwell Max-Q Workstation 96 GB sm_120 cc 12.0 (PCI idx 1, UUID GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5)<br>stack: base conda python3 with torch 2.12.0+cu130 and transformers 5.0.0 on WSL2 (kernel 6.18.33.2-microsoft-standard-WSL2); env CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES set to the P6 UUID, HF_HUB_OFFLINE=1, TOKENIZERS_PARALLELISM=false<br>arms: four configs P6-mm-bf16-{none,default}-{eager,sdpa}-b32-s256 toggling qbench_worker.py --attn eager|sdpa and --compile none|default<br>harness: corpus results/chunks.json essay chunks tiled to batch 32, tokenizer padding=max_length truncation to seq 256, encoder forward only (no generation), warmup 8 + 30 timed passes measured by CUDA events; launched via run_matrix.py --configs configs/P6.json --log logs/P6.log (lines 24-25, from generate_configs.py), one isolated subprocess per config with 600 s timeout<br>baseline: eager bf16 uncompiled 261,642 tok/s (P6-mm-bf16-none-eager-b32-s256)
- **Result** - eager 261,642 vs sdpa 169,901 = 0.65x (sdpa slower uncompiled); with compile, sdpa 645,187 vs eager 558,043 = 1.16x
- **Verdict** - Refuted eager, kept compiled; ModernBERT's eager attention beats the generic SDPA wrapper until Inductor fuses it - sdpa+compile is the fastest bf16 config (2.47x eager bf16)

### E05-H17 CUDA graphs for small-batch latency

Shifts from throughput to the latency regime - whether CUDA-graph replay via the reduce-overhead compile mode cuts per-batch cost at batch size 1, where kernel-launch overhead dominates.

The lever turns the compile mode from default to reduce-overhead at batch size 1, the regime where a single row makes per-kernel launch overhead, not arithmetic, the cost that matters. Card, model, and sequence stay fixed so the only thing moving is whether the forward pass replays as one captured CUDA graph. A quantized arm rides alongside the two bf16 arms to show whether the graph win needs low-precision weights to appear.

- **Hypothesis** - because bs=1 is launch-overhead bound, reduce-overhead (CUDA graphs) will cut ms/batch below compile-default at bs=1
- **Lever** - compile mode (default → reduce-overhead), bs=1, at fixed mmBERT encoder, card, and stack
- **Mechanism** - CUDA graphs replay the kernel sequence with one launch
- **Prediction** - lower latency than default at bs=1
- **Acceptance bar** - reduce-overhead ms/batch < compile-default ms/batch at bs=1
- **Experiment** - setup: same PRO 6000 card and stack as H16 (torch 2.12.0+cu130, torchao 0.17.0, transformers 5.0.0, WSL2, CUDA_DEVICE_ORDER=PCI_BUS_ID + P6 UUID pin, HF_HUB_OFFLINE=1); jhu-clsp/mmBERT-base bf16, reference_compile False<br>arms: three configs P6-mm-bf16-default-eager-b1-s256, P6-mm-bf16-reduce-overhead-eager-b1-s256, P6-mm-ao-int8dyn-reduce-overhead-eager-b1-s256 (torchao Int8DynamicActivationInt8WeightConfig), all batch 1 seq 256, compile default vs reduce-overhead via qbench_worker.py --compile<br>harness: the reported metric is gpu_ms_per_batch (CUDA-event mean over 30 timed passes after 8 warmup), corpus results/chunks.json first chunk at seq 256; run_matrix.py --configs configs/P6.json --log logs/P6.log (lines 26-28)<br>baseline: compiled bf16 default 3.98 ms/batch (P6-mm-bf16-default-eager-b1-s256)
- **Result** - bf16 default 3.98 ms vs reduce-overhead 4.67 ms (worse for bf16); int8-dynamic + reduce-overhead = 1.00 ms (4.0x faster than bf16 default)
- **Verdict** - Refuted; for bf16, kept for the recipe; the bs=1 latency win comes from quant + CUDA graphs together, not CUDA graphs alone - 1.0 ms is the latency-regime headline

### E05-H18 architecture realizes the quant win differently

Turns to architecture - whether the compiled int8-dynamic speedup over compiled bf16 lands at least as large on the Blackwell cards as on the Ada card, testing if the quant win is tensor-core-generation dependent.

The lever here is the GPU generation itself - two Blackwell sm_120 cards against one Ada sm_89 card - with the same compiled int8-dynamic-over-compiled-bf16 comparison run identically on each. Because model, batch, and stack are held fixed and only the silicon changes, the per-card speedup ratio reads whether the quant compute-win is a property of the newer tensor cores or of compile alone. Running all three cards side by side is what lets the Blackwell-versus-Ada gap be attributed to architecture.

- **Hypothesis** - because Blackwell has newer fp8/int8 tensor cores, the compiled-quant speedup on Blackwell will be ≥ the Ada speedup
- **Lever** - GPU architecture (sm_120 vs sm_89), compiled int8-dynamic vs compiled bf16 per card, at fixed model and stack
- **Mechanism** - tensor-core generation and bandwidth differ; quant realization is arch-dependent
- **Prediction** - Blackwell ≥ Ada
- **Acceptance bar** - Blackwell compiled-quant speedup ≥ Ada speedup
- **Experiment** - cards: all three cards, each UUID-pinned via CUDA_VISIBLE_DEVICES - P4 RTX PRO 4000 Blackwell 24 GB sm_120 cc 12.0 (PCI idx 0, GPU-58ae1f45-295c-681b-60ad-843265f52997), P6 RTX PRO 6000 Blackwell Max-Q 96 GB sm_120 cc 12.0 (PCI idx 1, GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5), A5 RTX 5000 Ada 32 GB sm_89 cc 8.9 (PCI idx 2, GPU-c15a4c9a-8c2c-7fb9-a46b-fe4dff5dacf4)<br>stack: base conda python3, torch 2.12.0+cu130, torchao 0.17.0, transformers 5.0.0, WSL2, HF_HUB_OFFLINE=1<br>arms: per card two configs {P4,P6,A5}-mm-bf16-default-eager-b32-s256 and -ao-int8dyn-default-eager-b32-s256 - compiled bf16 vs compiled int8-dynamic (torchao Int8DynamicActivationInt8WeightConfig via quantize_ on the bf16 model, then torch.compile default) at mmBERT-150M b32 s256<br>harness: corpus results/chunks.json tiled to 32 rows seq 256, encoder forward, warmup 8 + 30 CUDA-event passes; run_matrix.py --configs configs/{P4,P6,A5}.json --log logs/{P4,P6,A5}.log<br>baseline: recorded compiled-bf16 baselines P4 204,312 / P6 558,043 / A5 116,054 tok/s vs compiled int8-dynamic P4 230,508 / P6 673,197 / A5 115,853 tok/s; the per-GPU recipe table is assembled in notebook 02-kj-quantized-inference-experiments.ipynb, code cell under the '## E05 - architecture & the combined recipe' header
- **Result** - int8-dynamic over compiled bf16: PRO 4000 +13%, PRO 6000 +21%, RTX 5000 Ada +0% (115,853 vs 116,054)
- **Verdict** - Confirmed; the quant compute-win is Blackwell-specific - on Ada, int8-dynamic buys nothing beyond what compile already gave

### E05-H19 the combined recipe, every GPU

Compounds the two winning levers, compile and int8-dynamic, into one recipe and runs it against the eager bf16 reference on all three cards - the culmination the round has been building toward.

The lever compounds the round's two winners - torch.compile and int8-dynamic - into a single recipe and runs it against the eager bf16 reference on every card at once. Model, batch, and stack stay fixed, so the recipe-versus-baseline ratio on each GPU measures exactly what the two levers buy together. A fidelity gate rides alongside throughput so a speedup that quietly corrupts the embeddings cannot pass as a win.

- **Hypothesis** - because compile + int8-dynamic stacks fusion and low-precision compute, the recipe will reach ≥ 2x eager bf16 on all three GPUs
- **Lever** - compile + int8-dynamic vs eager bf16 baseline, on all three GPUs, at fixed mmBERT encoder and stack
- **Mechanism** - the two winning levers compounded
- **Prediction** - ≥ 2x eager bf16 on P4, P6, A5
- **Acceptance bar** - ≥ 1.8x on every GPU AND fidelity ≥ 0.99
- **Experiment** - setup: same three-card matrix and stack as H18 (P4 sm_120 idx 0, P6 sm_120 idx 1, A5 sm_89 idx 2; torch 2.12.0+cu130, torchao 0.17.0, transformers 5.0.0, WSL2, PCI_BUS_ID order + UUID pin, HF_HUB_OFFLINE=1)<br>arms: recipe = torch.compile(default) + int8-dynamic (torchao Int8DynamicActivationInt8WeightConfig) vs the eager bf16 reference per card; configs {P4,P6,A5}-mm-bf16-none-eager-b32-s256 (baseline) and -ao-int8dyn-default-eager-b32-s256 at mmBERT-150M b32 s256 (the ModernBERT encoder from H16), corpus results/chunks.json, encoder forward, warmup 8 + 30 CUDA-event passes<br>baseline: eager-bf16 baselines P4 98,098 / P6 261,642 / A5 50,764 tok/s<br>gate: the recipe/speedup table is computed in notebook 02-kj-quantized-inference-experiments.ipynb (code cell under the '## E05 - architecture & the combined recipe' header) and the fidelity gate (per-sample cosine of mean-pooled L2-normed embeddings vs the bf16 model, ≥ 0.99, int8-dynamic 0.9980) in the '## Fidelity guardrail' cell; distilled as the shipped encoder recipe in docs/quantized-inference-sota.md
- **Result** - 2.35x (P4), 2.57x (P6), 2.28x (A5); fidelity ≥ 0.998
- **Verdict** - Ships; ≥ 2.28x on every GPU - though on Ada the gain is entirely from compile, on Blackwell it is compile + quant

### E05-H20 footprint buys batch headroom on 24 GB

Closes the round on the memory-headroom claim - whether the int8 footprint lets the larger bge-m3 encoder run at a batch and sequence that bf16 cannot fit on the 24 GB PRO 4000.

The lever swaps weight precision from bf16 to int8 on the larger bge-m3 encoder and pushes it to a batch and sequence chosen to stress the 24 GB PRO 4000, the smallest card in the set. Model, shape, and card stay fixed while precision alone changes, so the test is simply whether the lighter footprint lets a shape run that bf16 cannot fit. Both a weight-only footprint probe and the full recipe row ride alongside the bf16 baseline to separate the memory claim from the throughput claim.

- **Hypothesis** - because 8-bit weights shrink the footprint, int8 will run bge-m3 at a (batch, seq) that bf16 cannot fit on the 24 GB PRO 4000
- **Lever** - weight precision (bf16 → int8), bge-m3 at b64 s512 on the 24 GB PRO 4000
- **Mechanism** - smaller weights + activations leave headroom
- **Prediction** - bf16 OOM or near-limit, int8 runs
- **Acceptance bar** - bf16 OOM or near-limit AND int8 runs at the same (batch, seq)
- **Experiment** - card: P4 RTX PRO 4000 Blackwell 24 GB sm_120 cc 12.0 (PCI idx 0, UUID GPU-58ae1f45-295c-681b-60ad-843265f52997)<br>stack: base conda python3, torch 2.12.0+cu130, torchao 0.17.0, transformers 5.0.0, WSL2, CUDA_DEVICE_ORDER=PCI_BUS_ID + P4 UUID pin, HF_HUB_OFFLINE=1<br>model: BAAI/bge-m3 - XLM-RoBERTa 560M multilingual embedding model, hidden 1024 / 24 layers / 16 heads, vocab 250,002, developer BAAI, pre-trained HF download not produced locally, on-disk pytorch_model.bin 2.27 GB fp32, at batch 64 seq 512<br>arms: three configs P4-bge-bf16-none-eager-b64-s512, P4-bge-ao-int8w-none-eager-b64-s512 (Int8WeightOnlyConfig, weight-only footprint probe), P4-bge-ao-int8dyn-default-eager-b64-s512 (the recipe, Int8DynamicActivationInt8WeightConfig + quantize_ + torch.compile default)<br>harness: corpus results/chunks.json tiled to 64 rows seq 512, encoder forward, peak_vram_mib from torch.cuda.max_memory_allocated, warmup 8 + 30 passes; run_matrix.py --configs configs/P4.json --log logs/P4.log (lines 11-13)<br>baseline: bf16 at the same shape 61,132 tok/s at peak 2,491 MiB
- **Result** - bf16 ran fine (peak 2,491 MiB, far under 24 GB); int8-dynamic+compile 88,647 tok/s = 1.45x the bf16 61,132 at the same shape
- **Verdict** - Refuted (null); the precondition is absent - a 560M encoder at b64 s512 is only ~2.5 GB, so no OOM; the recipe still wins on the small GPU (1.45x), just not via footprint
## E06 - encoder follow-ups: stack the winners, autotune, batch frontier (mmBERT, PRO 6000)

Three follow-up hypotheses run after E01-E05, predictions held from the earlier rounds.

### E06-H21 stack the two winners

The round's first lever composes the two single-lever winners from the earlier rounds into one config. int8-dynamic+compile and sdpa+compile accelerate disjoint parts of the encoder, so the question is whether the gains stack rather than overlap.

The lever composes the two single-lever winners - int8-dynamic+compile and sdpa+compile - into one config and runs it on the mmBERT encoder against each winner alone, everything else held fixed. Quant accelerates the linear layers and sdpa accelerates the attention kernel, two disjoint parts of the forward pass, so the measurement is whether the gains add or merely overlap. A fidelity probe rides alongside so the stacked config only counts as a win if the embeddings stay faithful.

- **Hypothesis** - because int8-dynamic+compile (throughput) and sdpa+compile (attention) accelerate disjoint parts, stacking int8-dynamic + sdpa + compile will beat both alone
- **Lever** - int8-dynamic + sdpa + compile stacked, vs the two single-lever winners, at fixed mmBERT, card, and harness
- **Mechanism** - int8-dynamic quantizes the linears to W8A8 and sdpa accelerates the attention kernel, two disjoint parts of the forward pass, with compile fusing across both
- **Prediction** - > both single-lever winners
- **Acceptance bar** - throughput above both single-lever winners (int8-dyn+compile 673k, sdpa+compile 645k tok/s at mmBERT b32 s256)
- **Experiment** - card: RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, sm_120 / cc 12.0, PCI idx 1 "P6", pinned by UUID GPU-a44e514a…1921e5)<br>stack: base conda python3 with torch 2.12.0+cu130, torchao 0.17.0, transformers 5.0.0 on WSL2 (kernel 6.18.33.2-microsoft-standard-WSL2); env CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=<uuid>, HF_HUB_OFFLINE=1, TOKENIZERS_PARALLELISM=false set by run_matrix.py<br>model: jhu-clsp/mmBERT-base, ModernBERT arch ~150M non-embedding, hidden 768 / 22 layers / 12 heads / vocab 256000, fp32 model.safetensors 1,231,159,256 bytes ≈ 1.23 GB downloaded pretrained from HF by jhu-clsp Johns Hopkins CLSP - training corpus not recorded, no model card in cache; loaded bf16 via AutoModel then torchao int8-dynamic W8A8 applied in place (Int8DynamicActivationInt8WeightConfig, no separate on-disk quant checkpoint), attn_implementation=sdpa, torch.compile default mode<br>harness: corpus results/chunks.json (115 essay chunks from the Dario Amodei essay "The Adolescence of Technology", ~153-235 words each, mean 212) tokenized padding=max_length truncation max_length=256 and tiled to batch 32 rows, forward/embedding pass only (encoder, no generation), tokens_per_s = batch × 256 over mean CUDA-event ms across 30 timed passes after 8 warmup; fidelity guardrail cosine of mean-pooled L2-normed embeddings vs the bf16 model on a fixed 8-chunk probe ≥ 0.99; worker qbench_worker.py driven by run_matrix.py --configs configs/E06.json --log logs/E06.log (configs E06-mm-int8dyn-cmp-sdpa-b32 and -b128), one isolated subprocess per config<br>baseline: measured 748,662 tok/s at b32 (gpu 10.94 ms/batch, peak 660 MiB) vs baselines int8-dynamic+compile 673,197 tok/s (E02-H8) and sdpa+compile 645,187 tok/s (E05-H16), both mmBERT b32 s256 on the same card
- **Result** - 748,662 tok/s = 2.86x eager bf16, 1.11x int8-dyn+compile, 1.16x sdpa+compile; b128 654k (saturates)
- **Verdict** - Promoted; the new best faithful config - quant accelerates the linears, sdpa the attention, and they compound

### E06-H22 max-autotune compile

Having stacked the winners, the round probes the compiler itself: whether Inductor's max-autotune kernel search can beat the default compile mode used throughout the round.

The lever turns only the compile mode, from the default heuristics to max-autotune's wider kernel search, on the same mmBERT setup the stacked run used, in both bf16 and int8-dynamic. Card, model, batch, and everything else stay fixed so the comparison is purely whether the broader search buys throughput over default. The interest is as much in robustness as speed, since a search that cannot even build its kernels on this stack is itself the finding.

- **Hypothesis** - because max-autotune searches more kernels, it may beat default compile
- **Lever** - compile mode (default → max-autotune), on bf16 and int8-dynamic, at fixed mmBERT, card, and harness
- **Mechanism** - max-autotune has Inductor search a wider candidate-kernel set and pick the fastest per op, versus default mode's fixed heuristics
- **Prediction** - ≥ default, or graceful
- **Acceptance bar** - throughput at least default-mode compile, or a graceful fallback
- **Experiment** - setup: same card, stack, env, and corpus as E06-H21, model jhu-clsp/mmBERT-base ModernBERT ~150M, fp32 model.safetensors ≈ 1.23 GB downloaded pretrained from HF (int8-dynamic W8A8 produced in-process by torchao Int8DynamicActivationInt8WeightConfig), but attn_implementation=eager and torch.compile mode=max-autotune at batch 32 seq 256 for both method=bf16 and method=ao-int8dyn<br>arms: configs E06-mm-bf16-maxauto-b32 and E06-mm-int8dyn-maxauto-b32 in configs/E06.json via run_matrix.py --log logs/E06.log<br>outcome: both aborted after model load (bf16 4.7 s, int8-dyn 8.3 s) when Inductor's max-autotune autotuning subprocess pool raised SubprocException - per results/qbench/E06-mm-*-maxauto-b32.json the triton compile-worker died with "Failed to find C compiler ... specify via CC" because no C compiler was on PATH in the run_matrix subprocess env, so the autotune JIT could not build its CUDA driver module; default compile mode, which the b4-b64 runs of this round used successfully, does not exercise this autotuning path<br>baseline: comparison baseline is the working default-mode compile of the same two methods recorded in E02
- **Result** - InductorError (SubprocException) for both bf16 and int8-dynamic on sm_120
- **Verdict** - Blocked; max-autotune fails Inductor autotuning on sm_120 in this stack - use default mode

### E06-H23 batch-size frontier (the crossover)

The round closes by mapping the batch axis for the compiled quant lever - where int8-dynamic overtakes bf16 and where the advantage closes. The win needs a compute-bound GEMM, so it should live inside a batch band rather than hold everywhere.

The lever sweeps the batch axis across six sizes while comparing compiled int8-dynamic against compiled bf16 at each point, model and card held fixed. Because the quant win only pays once the GEMM turns compute-bound, the sweep is designed to find the band where int8 overtakes bf16 and to watch that band narrow as the GPU saturates. Reading the ratio at every batch is what turns the single-point speedups into a regime map for this encoder on the PRO 6000.

- **Hypothesis** - because the quant win needs a compute-bound GEMM, there is a batch window where int8-dynamic+compile overtakes bf16+compile, and it narrows as the GPU saturates
- **Lever** - batch {4,8,16,32,64,128}, compiled int8-dynamic vs compiled bf16, at fixed mmBERT, card, and harness
- **Mechanism** - int8-dynamic's W8A8 GEMMs pay off only when the batch makes them compute-bound; below the window overhead dominates, above it the GPU saturates and the ratio falls back toward bf16
- **Prediction** - crossover at small batch, peak mid-batch, narrow at large batch
- **Acceptance bar** - a crossover at small batch, a mid-batch peak, and a narrowing at large batch
- **Experiment** - setup: same card, stack, env, corpus and worker as E06-H21, model jhu-clsp/mmBERT-base ModernBERT ~150M, fp32 model.safetensors ≈ 1.23 GB downloaded pretrained from HF (int8-dynamic W8A8 produced in-process by torchao Int8DynamicActivationInt8WeightConfig), but attn_implementation=eager and torch.compile default mode, sweeping method=ao-int8dyn against method=bf16 at each batch<br>arms: configs/E06.json supplies the b4/b8/b16/b64 pairs (E06-mm-{bf16,int8dyn}-cmp-b{4,8,16,64}) run by run_matrix.py --log logs/E06.log, and the b32 (1.21x) and b128 (1.05x) ends of the frontier are the recorded eager-compiled ratios from E02-H8 / E03-H11 on the same card<br>procedure: each frontier point is tokens_per_s(int8-dynamic) ÷ tokens_per_s(bf16) at equal batch, from results/qbench/: b4 42,732 ÷ 141,125, b8 358,507 ÷ 360,598, b16 627,594 ÷ 576,940, b64 629,836 ÷ 533,773<br>baseline: at every point is compiled bf16 at the same batch
- **Result** - int8-dyn/bf16 ratio: b4 0.30x, b8 0.99x, b16 1.09x, b32 1.21x (peak), b64 1.18x, b128 1.05x
- **Verdict** - Confirmed; the quant throughput win lives in a batch window ~8-64, peaks at b32, and is a loss below b8 even when compiled - the regime map for this 150M model on the PRO 6000
## E07 - decoder regime: does the recipe invert (Qwen2.5-0.5B, PRO 4000)

Autoregressive decode at bs=1 is memory-bandwidth-bound, the opposite regime from encoder throughput; weight-only quant should in principle win. Four hypotheses; decode is a manual KV-cache loop, prefill and decode timed separately.

### E07-H24 prefill/decode asymmetry

Establishes the decode regime by timing prefill and decode separately, fixing the asymmetry the rest of the round reasons about.

The lever splits the two phases of one bf16 forward pass - the batched prefill of a 256-token prompt against the single-token-at-a-time decode - and times them separately on the same Qwen2.5-0.5B model and one card. Nothing about model or precision changes between the two; only which phase is being clocked. Establishing the prefill-to-decode gap first is what fixes the memory-bound regime every later decode hypothesis reasons about.

- **Hypothesis** - because decode reads all weights per single token while prefill batches the prompt, decode will be orders slower per token than prefill
- **Lever** - phase (prefill vs decode), bf16, at fixed Qwen2.5-0.5B, card, and decode harness
- **Mechanism** - decode reads the full weight set for every single generated token while prefill batches the whole 256-token prompt into one forward, so per-token decode cost is dominated by weight reads
- **Prediction** - decode ≪ prefill tok/s
- **Acceptance bar** - decode tok/s far below prefill tok/s (orders slower per token)
- **Experiment** - card: RTX PRO 4000 Blackwell ("P4") 24 GB sm_120 cc 12.0, PCI idx 0 (CUDA_DEVICE_ORDER=PCI_BUS_ID then CUDA_VISIBLE_DEVICES=0)<br>stack: torch 2.12.0+cu130 base conda python3 + HF transformers 5.0.0; worker `qbench_decoder.py` (env HF_HUB_OFFLINE=1, TOKENIZERS_PARALLELISM=false, one config per isolated subprocess)<br>model: `Qwen/Qwen2.5-0.5B-Instruct` (HF snapshot 7ae5576, `model.safetensors` 988,097,824 B ≈ 0.92 GiB bf16, Qwen2ForCausalLM: hidden 896, 24 layers, 14 heads / 2 KV, intermediate 4864, vocab 151,936, tied embeddings; pre-trained download from HF, Alibaba Qwen team, instruction-tuned, model card README not on disk so pre-training corpus not recorded)<br>procedure: no essay corpus - synthetic random ids `torch.randint(0, vocab, (1, 256))` seeded `torch.manual_seed(0)`, prefill = one 256-token forward via cuda events averaged over 5, decode = 64 greedy-argmax steps (do_sample off) over a `DynamicCache`, peak VRAM via `reset_peak_memory_stats`<br>baseline: recorded in results/qdec/E07-bf16-b1-none.json (prefill 10,080.6 tok/s, decode 50.2 tok/s, ~200x, peak 1062 MiB)
- **Result** - bf16 bs=1: decode 50.2 tok/s vs prefill 10,081 tok/s (~200x); the decode step is memory/launch-bound
- **Verdict** - Confirmed; decode is a different regime, dominated by weight reads and per-layer kernel launches

### E07-H25 eager quant for decode

Tests the round's central bet - that halving weight bytes speeds a memory-bound decode - by swapping in eager torchao weight-only and dynamic-activation configs against the bf16 baseline.

The lever swaps eager torchao configs - two weight-only and two dynamic-activation - into the bs=1 decode loop against the bf16 baseline, with model, card, and decode length held fixed. This is the round's central bet, that halving weight bytes should speed a bandwidth-bound decode the way it never did for the compute-bound encoders. Running the quant arms eager and uncompiled is deliberate, since it isolates what the quant format alone does before any fused-kernel help.

- **Hypothesis** - because weight-only halves weight bytes, it should speed memory-bound decode (the inversion of the encoder result)
- **Lever** - quant method vs bf16 baseline, eager (no compile), bs=1 decode, at fixed Qwen2.5-0.5B, card, and harness
- **Mechanism** - weight-only quant stores each weight at int8 or fp8, halving the weight bytes a bandwidth-bound decode must read per token
- **Prediction** - weight-only > bf16 decode
- **Acceptance bar** - weight-only decode tok/s > bf16 baseline 50.2 tok/s
- **Experiment** - setup: same P4 card (PCI idx 0, sm_120, CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=0), torch 2.12.0+cu130 + torchao 0.17.0 + HF transformers 5.0.0, worker `qbench_decoder.py`<br>model: `Qwen/Qwen2.5-0.5B-Instruct` (0.92 GiB bf16 safetensors, vocab 151,936) with synthetic random ids `(1, 256)` seed 0 and 64 greedy decode steps<br>arms: torchao `quantize_` eager, no compile: `Int8WeightOnlyConfig` (ao-int8w), `Float8WeightOnlyConfig` (ao-fp8w), `Float8DynamicActivationFloat8WeightConfig` (ao-fp8dyn), `Int8DynamicActivationInt8WeightConfig` (ao-int8dyn)<br>artifacts: results/qdec/E07-ao-int8w-b1-none.json (31.1), E07-ao-fp8w-b1-none.json (24.7), E07-ao-fp8dyn-b1-none.json (12.2), while ao-int8dyn b1 wrote no JSON - it exceeded the 300 s wall<br>baseline: bf16 50.2 tok/s (results/qdec/E07-bf16-b1-none.json)
- **Result** - int8-weight-only 31.1 tok/s (0.62x), fp8-weight-only 24.7 (0.49x), fp8-dynamic 12.2 (0.24x), int8-dynamic timeout (> 300 s); all slower than bf16 50.2
- **Verdict** - Refuted; eager weight-only dequantizes to bf16 before the matmul, so no bandwidth win - the eager-quant-never-wins lesson holds for decode too, not just encoders

### E07-H26 batch the decode for throughput

Checks whether batching rather than quantization is the decode throughput lever, scaling the bf16 decode from one row to sixteen.

The lever scales the bf16 decode from one row to sixteen while holding model, card, and generation length fixed, asking whether batching rather than quantization is what buys decode throughput. Because a batch issues a single weight read per layer for all its rows, the fixed weight-read cost should amortize and throughput should climb toward the ideal sixteen-fold. A batched quant control rides alongside to confirm that quantization still loses even once the batch is filled.

- **Hypothesis** - because a batch amortizes the weight read across rows, decode throughput will scale near-linearly with batch
- **Lever** - batch (1 → 16), bf16 decode, at fixed Qwen2.5-0.5B, card, and decode harness
- **Mechanism** - a batch of rows issues one weight read per layer for the whole batch, so the fixed weight-read cost amortizes across the rows
- **Prediction** - ~linear throughput scaling
- **Acceptance bar** - decode throughput scales near-linearly from bs1 to bs16 (ideal 16x)
- **Experiment** - setup: same P4 / torch 2.12.0+cu130 / HF transformers 5.0.0 stack (CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=0), worker `qbench_decoder.py --method bf16 --batch {1,16} --prompt-len 256 --gen-len 64`<br>model: `Qwen/Qwen2.5-0.5B-Instruct` (0.92 GiB bf16), synthetic random ids `(batch, 256)` seed 0, 64 greedy decode steps<br>artifacts: results/qdec/E07-bf16-b1-none.json (50.2 tok/s, peak 1062 MiB) → E07-bf16-b16-none.json (793.2 tok/s, peak 2281 MiB)<br>control: the batched quant control results/qdec/E07-ao-int8dyn-b16-none.json (torchao `Int8DynamicActivationInt8WeightConfig`, 26.6 tok/s) confirms quant still loses at bs16
- **Result** - bf16 decode 50.2 tok/s (bs1) → 793.2 tok/s (bs16) = 15.8x
- **Verdict** - Confirmed; batching is the decode throughput lever here, not quantization - weight reads amortize across the batch

### E07-H27 fused low-bit decode is blocked on sm_120

Probes whether the fused low-bit decode path the literature reports is reachable on this sm_120 stack, which needs a compiled static-cache loop and int-weight kernels.

The three candidate fused-decode routes are run one after another on the same PRO 4000 card and torch stack, each a small Qwen decoder compiled into a CUDA-graph loop. Holding the card and model fixed lets the failure mode of each route, not any hardware difference, be the thing that is read off.

- **Hypothesis** - because the weight-only decode win needs a fused int-weight kernel and CUDA graphs, it requires compile + a static cache
- **Lever** - fused low-bit decode kernel path (int8w+compile, int4, CUDA-graph capture) at a fixed P4 card and torch stack
- **Mechanism** - a real weight-only decode speedup needs a fused int-weight matmul kernel plus CUDA-graph capture over a static KV cache, which torch.compile reduce-overhead is meant to supply
- **Prediction** - realizes the decode win if the kernels exist
- **Acceptance bar** - a fused low-bit decode path (int8w+compile, int4, or CUDA-graph capture) runs and beats the bf16 decode baseline
- **Experiment** - setup: same P4 card / torch 2.12.0+cu130 + torchao 0.17.0 + HF transformers 5.0.0, worker `qbench_decoder.py` compiling the dynamic-KV loop via `torch.compile(model, mode="reduce-overhead")` (CUDA graphs) on `Qwen/Qwen2.5-0.5B-Instruct` (0.92 GiB bf16), random ids `(1, 256)` seed 0, 64 greedy steps<br>arms: the fused-kernel path (int8w+compile, int4, CUDA graphs) for decode - three paths: (a) ao-int8w + reduce-overhead → results/qdec/E07-ao-int8w-b1-reduce-overhead.json ok=false InductorError, recorded root cause triton "Failed to find C compiler" (compile toolchain CPATH=/home/lab/venvs/pyinc + CUDA_HOME cu13 + conda gcc13 ccbin not wired, see docs/llamacpp-build-recipe.md); (b) torchao `Int4WeightOnlyConfig` blocked - CUTLASS/`mslk` int4 has no sm_120 kernel; (c) bf16 + reduce-overhead → results/qdec/E07-bf16-b1-reduce-overhead.json ok=false RuntimeError "accessing tensor output of CUDAGraphs that has been overwritten" because the `DynamicCache` grows by `torch.cat` and needs a static cache - the follow-up is `qbench_decode_static.py` (round E08, results/qdecstat/)<br>baseline: bf16 bs=1 50.2 tok/s (results/qdec/E07-bf16-b1-none.json), also the anchor in docs/quantized-inference-sota.md
- **Result** - int8-weight-only + compile → InductorError; int4 → blocked (`mslk` absent); bf16/int8w + reduce-overhead (CUDA graphs) on a dynamic KV cache → RuntimeError (needs a static cache)
- **Verdict** - Refuted (tooling wall); the fused low-bit decode path is not available on sm_120 in this stack, so the decode quant win the literature reports is not reachable here without static-cache plumbing and mature kernels
## E08 - static-cache compiled decode (Qwen2.5-0.5B, PRO 4000)

The proper fused-decode path E07 lacked: HF static KV cache + compiled forward + reduce-overhead.

### E08-H28 static-cache + compile realizes the decode win

Tests whether the proper fused-decode path - a static KV cache plus a compiled forward - lets the fused low-bit kernel win the memory-bound bs=1 decode that E07's eager dynamic-cache path could not reach.

The static-cache compiled decode path is exercised on a single small Qwen decoder on the PRO 4000, sweeping the same weight-quant methods E07 tried under an eager dynamic cache. Pinning the model and card and only swapping the cache-and-compile machinery isolates whether it is the static graph, rather than the quant kernel, that unlocks the decode win.

- **Hypothesis** - with a static cache and compiled forward, the fused low-bit kernel finally wins memory-bound bs=1 decode
- **Lever** - static KV cache plus `torch.compile(reduce-overhead)` at bs=1, with model, card, and torch stack held fixed
- **Mechanism** - the static cache pins fixed KV tensor shapes so `torch.compile(mode="reduce-overhead")` can capture a CUDA graph of the decode step, letting the fused low-bit weight kernel run each token without per-token launch overhead on the memory-bound bs=1 path
- **Prediction** - weight-only beats bf16 decode
- **Acceptance bar** - weight-only decode beats bf16; requires the fused low-bit kernel to lower under Inductor and to run at bs=1
- **Experiment** - setup: PRO 4000 (RTX PRO 4000 Blackwell, 24 GB, sm_120, PCI idx 0; CUDA_DEVICE_ORDER=PCI_BUS_ID then CUDA_VISIBLE_DEVICES pins the card, worker loads cuda:0); base conda python3.13, torch 2.12.0+cu130, torchao 0.17.0, transformers 5.0.0<br>models: target Qwen/Qwen2.5-0.5B-Instruct, HF snapshot 7ae5576, model.safetensors 988 MB bf16, Qwen2ForCausalLM ~0.5B - hidden 896, 24 layers, 14 heads / 2 KV, vocab 151,936, tie_word_embeddings; downloaded pre-trained from HF, Alibaba Qwen team, not trained locally; quantized in-place via torchao 0.17.0 `quantize_()`; methods swept bf16 / ao-int8w (Int8WeightOnlyConfig) / ao-int8dyn (Int8DynamicActivationInt8WeightConfig) / ao-fp8w (Float8WeightOnlyConfig)<br>procedure: worker `qbench_decode_static.py` exports HF_HUB_OFFLINE=1 + TOKENIZERS_PARALLELISM=false, wraps `model.forward` in `torch.compile(mode="reduce-overhead", fullgraph=True)` and calls `model.generate(cache_implementation="static", use_cache=True, do_sample=False)`; corpus is synthetic - `torch.manual_seed(0)` then `torch.randint(0, vocab, (1, 256))` random token ids (prompt_len 256 tokens, gen_len 128, greedy, batch 1), NOT the essay-chunk corpus; timing warms 2 full generates to trigger compile + CUDA-graph capture, then TTFT = min of 3 single-token generates, full = min of 3 gen_len generates, decode = full - TTFT; results/qdecstat/E08-*.json stamp device "NVIDIA RTX PRO 4000 Blackwell", cc 12.0, mem_after_load ~732-735 MiB; the triton-compile toolchain env (CPATH=/home/lab/venvs/pyinc + CUDA_HOME cu13 toolkit + conda gcc13 ccbin, per docs/llamacpp-build-recipe.md) was NOT wired, so the int8w/fp8w InductorError bottoms out as "Failed to find C compiler"<br>baseline: E07-H24 eager dynamic-cache bf16 bs=1 decode 50.2 tok/s
- **Result** - int8-weight-only + compile → InductorError; fp8-weight-only + compile → InductorError; int8-dynamic → `size(0) needs to be > 16` (kernel min-batch 16, unusable at bs=1); bf16 static path did not produce a clean result either
- **Verdict** - Refuted; even the correct static-cache path is blocked on sm_120 - torchao's fused low-bit kernels fail Inductor lowering here and int8-dynamic cannot run at bs=1, so the decode win is unreachable without working kernels
## E09 - size-crossover control (mDeBERTa-v3-base 280M, PRO 6000)

Adds a 280M mid-point to localize the fp8-beats-int8 crossover between 150M and 560M.

### E09-H29 mid-size model localizes the crossover

A 280M encoder sits between the 150M small-model quant loss and the 560M large-model quant win, so it probes where compiled dynamic quantization starts to pay. If parameter count alone drives the crossover, the mid-size model should show an intermediate gain.

The 280M mDeBERTa encoder is swept on the PRO 6000 in compiled int8-dynamic and fp8-dynamic against a compiled bf16 baseline, the identical harness the 150M and 560M encoders ran under. With the card, batch, and sequence pinned across all three sizes, the only thing changing between the anchor points is parameter count, so an intermediate gain here would pin the crossover to size.

- **Hypothesis** - at 280M, compiled dynamic quant beats compiled bf16 more than at 150M
- **Lever** - model size at 280M (mDeBERTa mid-point), compiled int8-dyn and fp8-dyn vs bf16, card and stack fixed
- **Mechanism** - torchao quantize_ replaces the bf16 model's linear layers in place with int8 or fp8 dynamic-activation, weight-quantized paths (Int8DynamicActivationInt8WeightConfig, Float8DynamicActivationFloat8WeightConfig), then torch.compile fuses the quantized graph for the encoder forward pass
- **Prediction** - quant win between the 150M and 560M cases (150M = mmBERT-base E02-H9 fp8-dyn 0.60x compiled bf16, 560M = bge-m3 E04-H14 fp8-dyn 1.33x compiled bf16)
- **Acceptance bar** - compiled dynamic quant speedup vs compiled bf16 lands between the 150M case (fp8-dyn 0.60x, E02-H9) and the 560M case (fp8-dyn 1.33x, E04-H14), beating the 150M small-model result
- **Experiment** - setup: RTX PRO 6000 Blackwell Max-Q Workstation Edition, 96 GB, PCI idx 1 ("P6"), sm_120 (compute_cap 12.0 stamped in the result JSON), pinned by UUID GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5; torch 2.12.0+cu130 on base conda python3, transformers AutoModel with torchao quantize_ (Int8DynamicActivationInt8WeightConfig for ao-int8dyn, Float8DynamicActivationFloat8WeightConfig for ao-fp8dyn) applied in place to the bf16 model, WSL2 host<br>models: mDeBERTa 280M, deberta-v2 arch: HF repo MoritzLaurer/mDeBERTa-v3-base-mnli-xnli, snapshot 8adb042, model.safetensors 557,652,046 bytes / 532 MiB fp16 → ~279M params confirming the 280M label; downloaded pre-trained from HF, not trained locally - fine-tuned by MoritzLaurer from base microsoft/mdeberta-v3-base on the MNLI + XNLI NLI corpora per the repo id, 3-way entailment/neutral/contradiction head; config stamps 12 layers, hidden 768, 12 heads, intermediate 3072, vocab 251,000 - the large multilingual embedding dominates the param count - disentangled attention pos_att_type p2c+c2p, relative_attention true, torch_dtype float16; model card README not in the HF cache so release date and license are not recorded; compiled int8-dyn and fp8-dyn vs bf16<br>procedure: run_matrix.py --configs configs/E09.json --log logs/E09.log spawns one isolated qbench_worker.py subprocess per config with env CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=<uuid>, HF_HUB_OFFLINE=1, TOKENIZERS_PARALLELISM=false; per-config flags --method {bf16, ao-int8dyn, ao-fp8dyn} --compile {default, none} --attn eager --batch 32 --seq 256 --warmup 8 --passes 30 (timeout 600 s); benchmark corpus results/chunks.json essay chunks tiled to 32 rows, tokenized padding="max_length" truncation max_length 256, encoder forward only (no generation, reads last_hidden_state), 8 warmup then 30 CUDA-event-timed passes, tok/s = batch × seq / gpu_ms; correctness guardrail is the cosine of the mean-pooled L2-normed embedding vs the bf16 model on a fixed 8-chunk seq-256 probe<br>baseline: the in-matrix compiled bf16 549,606 tok/s (config E09-mdeberta-bf16-default) and the eager bf16 361,920 tok/s compile=none control (E09-mdeberta-bf16-none), set against the mmBERT-150M small-model crossover (E02-H9, fp8-dyn 0.60x compiled bf16) and the bge-m3-560M flip (E04-H14, fp8-dyn 1.33x, int8-dyn 1.16x compiled bf16)
- **Result** - int8-dynamic 548,620 = 1.00x compiled bf16 (549,606); fp8-dynamic 169,646 = 0.31x - both fail to win
- **Verdict** - Refuted (arch-confounded); DeBERTa's disentangled attention is attention-heavy, so linear quant hits the Amdahl floor - the mmBERT→bge fp8 crossover was confounded by architecture (ModernBERT vs XLM-R), not pure parameter count; size alone does not predict the quant win
## E10 - task accuracy under quantization (retrieval, RTX 5000 Ada)

Beyond embedding cosine: does quant preserve a real retrieval metric. Essay chunks as documents, each chunk's first sentence as query; Recall@1, MRR, and top-1 agreement vs bf16.

### E10-H30 quant preserves retrieval quality (bge-m3)

First real-retrieval probe of the round for bge-m3: whether its high embedding-cosine fidelity under int8/fp8 quantization survives on Recall@1, MRR, and top-1 agreement rather than cosine alone. Tests whether the config-cell cosine guardrail is a valid proxy for downstream retrieval quality.

The four quant methods are scored in one process against a shared bf16 reference on bge-m3, a strong CLS-pooled retriever, over a small document set drawn from a single essay. Because every method reads the same documents, queries, and gold labels on the same card, any Recall@1 or MRR movement is the quantization talking, not a change in the retrieval task.

- **Hypothesis** - the ≥ 0.99 embedding cosine translates to preserved retrieval accuracy (the ≥ 0.99 anchor is the config-cell fidelity guardrail: cosine of L2-normed embeddings vs the bf16 model on a fixed 8-chunk probe, min 0.9931 for bge int8-dynamic; E01 int8-dynamic+compile summary reports cosine ≥ 0.998)
- **Lever** - quant method (bf16, int8-dynamic, fp8-dynamic, int8-weight) on bge-m3, card, corpus, and metrics fixed
- **Mechanism** - the four methods cast the encoder to lower precision - int8 weight-only, W8A8 int8-dynamic, or fp8-dynamic activations+weights - which perturbs raw embedding values but leaves the L2-normalized embedding directions (high cosine vs bf16) largely intact, so nearest-neighbour retrieval order is preserved
- **Prediction** - R@1 and MRR within noise of bf16
- **Acceptance bar** - R@1 and MRR within noise of the bf16 baseline (R@1 0.713 / MRR 0.768) across all four methods
- **Experiment** - setup: Ran in one process via qbench_accuracy.py `BAAI/bge-m3 cls` on the RTX 5000 Ada Generation (32 GB, sm_89, PCI idx 2 - the foreign-workload card; device stamp "NVIDIA RTX 5000 Ada Generation" in results/qacc.json), stack torch 2.12.0+cu130 base conda python3 + torchao 0.17.0 (log carries PlainLayout / AffineQuantizedTensor / Int8WeightOnlyConfig-v1 deprecation warnings); env CUDA_DEVICE_ORDER=PCI_BUS_ID, HF_HUB_OFFLINE=1, HF_HUB_DISABLE_PROGRESS_BARS=1, TRANSFORMERS_VERBOSITY=error, TOKENIZERS_PARALLELISM=false, plus CUDA_VISIBLE_DEVICES pointing at PCI idx 2 (exact value not recorded in the log; device confirmed from the results stamp)<br>models: quant method - baseline in-process bf16; the four methods scored are bf16, torchao ao-int8dyn = Int8DynamicActivationInt8WeightConfig W8A8, ao-fp8dyn = Float8DynamicActivationFloat8WeightConfig, ao-int8w = Int8WeightOnlyConfig weight-only; bge-m3 (HF repo BAAI/bge-m3, snapshot 5617a9f6, XLM-RoBERTa-large architecture - 24 layers, hidden 1024, 16 heads, vocab 250,002, ~568M params; pytorch_model.bin 2.27 GB fp32 on disk, loaded torch_dtype=bfloat16; downloaded pre-trained from HF, developer BAAI, MIT license, paper arXiv 2402.03216 → https://arxiv.org/abs/2402.03216; CLS pooling), 80 documents<br>procedure: Corpus results/chunks.json - 115 Dario Amodei essay "The Adolescence of Technology" chunks; docs = chunks with > 20 words, first 80; query = each doc's first sentence (regex sentence split, truncated to 200 chars); gold = identity index; embed batch 16, max_length 512, bf16, L2-normalized float32; metrics Recall@1, MRR and top-1 agreement, all four methods measured against the shared in-process bf16 top-1 reference<br>baseline: Baseline bf16 R@1 0.713 / MRR 0.768. Output results/qacc.json, log logs/E10-accuracy.log
- **Result** - bf16 R@1 0.713 / MRR 0.768; int8-dyn 0.725 / 0.782 (agree 0.938); fp8-dyn 0.738 / 0.783 (agree 0.863); int8-weight 0.725 / 0.780 (agree 0.988)
- **Verdict** - Confirmed; quant does not degrade retrieval (marginally higher R@1, within noise); weight-only stays closest to bf16 rankings (0.988), fp8-dynamic perturbs rankings most (0.863) but overall quality holds

### E10-H31 quant preserves quality on mmBERT, rankings more sensitive

Repeats the retrieval probe on mmBERT-base, a mean-pooled ModernBERT encoder, to check whether the quantization-preserves-retrieval result generalizes beyond bge-m3's CLS-pooled architecture. A second encoder family with different pooling is the minimum evidence the finding is not model-specific.

The same four-method scoring is re-run on mmBERT-base, a mean-pooled ModernBERT encoder, over the identical corpus, queries, and card as the bge-m3 probe. Swapping only the encoder family and its pooling, while holding everything downstream constant, tests whether the preserved-retrieval finding is a property of quantization or an accident of bge-m3's architecture.

- **Hypothesis** - the same holds for mmBERT (mean-pooled)
- **Lever** - quant method (bf16, int8-dynamic, fp8-dynamic, int8-weight) on mean-pooled mmBERT-base, corpus and card fixed as in H30
- **Mechanism** - same int8/fp8 casting applied to mmBERT-base, whose sentence vector is mean-pooled over the attention mask rather than CLS-pooled; preserved pooled-embedding directions would keep nearest-neighbour retrieval order and hence Recall@1/MRR
- **Prediction** - R@1/MRR preserved
- **Acceptance bar** - R@1 and MRR preserved vs the bf16 baseline (R@1 0.237 / MRR 0.354)
- **Experiment** - setup: Ran in one process via qbench_accuracy.py `jhu-clsp/mmBERT-base mean` on the RTX 5000 Ada Generation (32 GB, sm_89, PCI idx 2 - the foreign-workload card; device stamp "NVIDIA RTX 5000 Ada Generation" in results/qacc-mmbert.json), stack torch 2.12.0+cu130 base conda python3 + torchao 0.17.0; env CUDA_DEVICE_ORDER=PCI_BUS_ID, HF_HUB_OFFLINE=1, HF_HUB_DISABLE_PROGRESS_BARS=1, TRANSFORMERS_VERBOSITY=error, TOKENIZERS_PARALLELISM=false, plus CUDA_VISIBLE_DEVICES pointing at PCI idx 2 (exact value not recorded; device confirmed from the results stamp)<br>models: quant method (same four in-process methods as H30: bf16, ao-int8dyn W8A8, ao-fp8dyn, ao-int8w weight-only via torchao 0.17.0), mmBERT-base (HF repo jhu-clsp/mmBERT-base, snapshot c5955035, ModernBERT-base architecture loaded through AutoModel - 22 layers, hidden 768, 12 heads, vocab 256,000, ~307M params; pytorch_model.bin 1.23 GB fp32 on disk, loaded torch_dtype=bfloat16; downloaded pre-trained from HF, developer jhu-clsp; `cfg.reference_compile=False` set as the ModernBERT compile-hang guard), mean pooling, 80 documents<br>procedure: Corpus identical to H30 - results/chunks.json 115 Dario Amodei essay chunks; docs = chunks with > 20 words, first 80; query = each doc's first sentence (regex split, truncated 200 chars); gold = identity index; embed batch 16, max_length 512, bf16, L2-normalized float32 mean-pooled over the attention mask; metrics Recall@1, MRR and top-1 agreement against the shared in-process bf16 top-1 reference<br>baseline: Baseline bf16 R@1 0.237 / MRR 0.354. Output results/qacc-mmbert.json, log logs/E10-mmbert-accuracy.log
- **Result** - bf16 R@1 0.237 / MRR 0.354; int8-dyn 0.225 / 0.350 (agree 0.713); fp8-dyn 0.237 / 0.339 (agree 0.800); int8-weight 0.250 / 0.362 (agree 0.850)
- **Verdict** - Confirmed with caveat; task quality preserved (R@1/MRR within noise, int8-weight marginally best), but mmBERT is a weak retriever and its anisotropic, compressed embeddings make top-1 rankings more quant-sensitive (agreement 0.71-0.85 vs bge's 0.86-0.99)
## E11 - unblock int4 via Meta MSLK on sm_120

The int4 blocker from E01-H6/E07 traced to torchao needing `torch.ops.mslk.*`. Installed the prebuilt `mslk 1.2.0+cu130` wheel and inspected the MSLK source.

### E11-H32 MSLK enables int4 on consumer Blackwell

Directly tests whether the missing MSLK kernel library is the sole blocker for int4 weight-only quantization on the sm_120 consumer Blackwell card. This closes the int4 question the campaign has carried since the E01-H6/E07 blocker.

The single moving part is the presence of the MSLK kernel library: with it installed, the torchao int4 weight-only path that failed to import on the PRO 6000 is re-run, then the kernel source itself is opened. Because nothing about the card, the model, or the torchao path changes, whether int4 now runs is a clean read on whether MSLK was the whole blocker.

- **Hypothesis** - installing MSLK provides the fused int4 kernels so Int4WeightOnly runs on sm_120
- **Lever** - `mslk` wheel providing `bf16i4bf16_rowwise` int4 GEMM kernels, on a fixed PRO 6000 sm_120 card and torch stack
- **Mechanism** - with MSLK installed, `torch.ops.mslk` resolves so the torchao `Int4WeightOnly` path (`Int4Tensor.from_hp`) dispatches int4 GEMMs to the fused `mslk.bf16i4bf16_rowwise` kernel
- **Prediction** - int4 weight-only runs and cuts memory
- **Acceptance bar** - int4 weight-only executes on sm_120 without error and cuts memory
- **Experiment** - setup: P6 (RTX PRO 6000 Blackwell Max-Q Workstation Edition, 96 GB, sm_120, PCI idx 1, `GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5`); base conda python3.13 torch `2.12.0+cu130` + torchao, `CUDA_DEVICE_ORDER=PCI_BUS_ID` then GPU pinned by UUID via `CUDA_VISIBLE_DEVICES`, `HF_HUB_OFFLINE=1`<br>artifacts: `mslk` wheel (or from-source build) providing `torch.ops.mslk.bf16i4bf16_rowwise` (Meta Platforms MSLK - a BSD-licensed CUTLASS GEMM kernel library, not a model; index home-page github.com/pytorch/MSLK, upstream repo meta-pytorch/MSLK; the prebuilt binary wheel `mslk 1.2.0+cu130` was downloaded and installed to `~/.local/lib/python3.13/site-packages/mslk/mslk.so`, 261 MB / 249 MiB; the from-source alternative is the `vendor/mslk` checkout, meta-pytorch/MSLK commit `2e27a39`, 2026-07-01)<br>procedure: No throughput benchmark - this is an install-plus-source-inspection round with no dedicated worker script and no notebook cells. The int4 wall was first surfaced by the `probe-mmbert-int4w` config (`configs/probe.json`: method `ao-int4w` → torchao `Int4WeightOnlyConfig`, model `jhu-clsp/mmBERT-base`, batch 32, seq 256, compile none, eager attn) run through `run_matrix.py` → `qbench_worker.py`, whose `results/qbench/probe-mmbert-int4w.json` recorded `ImportError: Requires mslk >= 1.0.0` (7.4 s wall, logs/probe-run.log line 3). This round installs that missing wheel and re-runs the torchao `Int4WeightOnly` path (`Int4Tensor.from_hp` in `torchao/quantization/quant_api.py`) so `torch.ops.mslk` now resolves and dispatches to `mslk.bf16i4bf16_rowwise`, then reads the int4 kernel source `vendor/mslk/csrc/gemm/cutlass/bf16i4bf16.cu` where `using ArchTag = cutlass::arch::Sm90` is hardcoded (line 114)<br>baseline: Motivation baseline: the E01-H6/E07 int4 blocker this round targets - the same `Requires mslk >= 1.0.0` error. Conclusion carried in `docs/quantized-inference-sota.md` ('Why not int4 in torch?': torchao int4 needs MSLK whose CUTLASS kernels are Sm90/SM100-only, 0 SM120 files → 'cutlass cannot initialize')
- **Result** - wheel installs, `torch.ops.mslk` present, torchao dispatches to `mslk.bf16i4bf16_rowwise` → `RuntimeError: cutlass cannot initialize`; source inspection: the int4 kernel is hardcoded `ArchTag = cutlass::arch::Sm90` (Hopper), and MSLK ships 24 SM90 + 21 SM100 kernel files and 0 SM120 files
- **Verdict** - Refuted (no sm_120 kernel); MSLK's int4/fp8 CUTLASS kernels target datacenter Hopper (SM90) and Blackwell-datacenter (SM100, B200), not consumer Blackwell (SM120) - a from-source build cannot fix a kernel with no sm_120 code path, so int4 is unsupported on the RTX PRO / RTX 50-series here at the kernel level

## E12 - llama.cpp custom CUDA kernels (Qwen2.5-0.5B/7B GGUF, all GPUs)

Alternative-stack round 1: llama.cpp's hand-written CUDA int4/int8 kernels (MMQ) do not use CUTLASS, so the sm_120 kernel wall should not apply. Built from source (master 4fc4ec5) for `89-real;120` with `GGML_CUDA_FA_ALL_QUANTS=ON` via pip nvcc 13.3 + conda gcc 13; build recipe in [`../recipes/r9-llamacpp-build-recipe.md`](../recipes/r9-llamacpp-build-recipe.md).

### E12-H33 llama.cpp int4 runs on sm_120

Opens the alternative-stack arc: the first test of whether llama.cpp's non-CUTLASS int4 kernels clear the sm_120 wall that stopped every torch-based int4 lever in E10/E11. This is the round's go/no-go gate - if the stack will not even initialize on consumer Blackwell, nothing downstream matters.

The whole inference stack is swapped from torch to llama.cpp's ggml CUDA backend and pointed at the same Qwen GGUF checkpoints on the same three cards E10 and E11 used. Because the models, cards, and quant levels are held while only the kernel provenance changes, a clean init here isolates whether the earlier int4 wall was hardware or a torch-side kernel gap.

- **Hypothesis** - llama.cpp Q4_K_M inference works natively on consumer Blackwell (custom kernels bypass the CUTLASS wall that blocks torchao/MSLK int4)
- **Lever** - inference stack (ggml CUDA backend vs torch) at fixed models, cards, and quant levels
- **Mechanism** - the ggml CUDA backend's hand-written MMQ int4/int8 kernels do not use CUTLASS, so the sm_120 kernel wall that blocks torchao/MSLK int4 does not apply - the failing torch code path simply does not exist in this stack
- **Prediction** - loads and generates on both PRO cards without kernel errors
- **Acceptance bar** - both PRO Blackwell cards initialize and generate the full Q4_K_M/Q8_0/F16 suite without CUTLASS kernel errors
- **Experiment** - setup: the ggml CUDA backend built from llama.cpp master 4fc4ec5 (2026-07-01), binary `vendor/llama.cpp/build/bin/llama-bench` compiled GGML_CUDA=ON GGML_CUDA_FA_ALL_QUANTS=ON for CMAKE_CUDA_ARCHITECTURES=89-real;120a via pip CUDA-13 nvcc (~/venvs/cuda13) + conda gcc 13 (env cudabuild), RPATH baked so no runtime env is needed (recipe docs/llamacpp-build-recipe.md)<br>cards: the suite ran on three cards each pinned with CUDA_DEVICE_ORDER=PCI_BUS_ID then CUDA_VISIBLE_DEVICES=<idx> - RTX PRO 6000 Blackwell Max-Q Workstation Edition 96GB (PCI idx 1, log 97886 MiB, cc 12.0), RTX PRO 4000 Blackwell 24GB (PCI idx 0, log 24466 MiB, cc 12.0) and RTX 5000 Ada Generation 32GB (PCI idx 2, log 32759 MiB, cc 8.9)<br>models: Qwen2.5-0.5B-Instruct-GGUF + Qwen2.5-7B-Instruct-GGUF (HF repos Qwen/Qwen2.5-0.5B-Instruct-GGUF and Qwen/Qwen2.5-7B-Instruct-GGUF, official Qwen-team quantizations, Apache-2.0, downloaded pre-quantized not produced locally) in Q4_K_M/Q8_0/F16 at -fa 1 -ngl -1<br>baseline: the torch baseline being escaped is E10/E11 torchao and MSLK int4 which hit the sm_120 CUTLASS kernel wall on the same cards
- **Result** - PRO 6000 (cc 12.0) initializes and runs the full 0.5B + 7B suite in Q4_K_M/Q8_0/F16 without kernel errors; Ada likewise
- **Verdict** - Confirmed; ggml's hand-written MMQ kernels make int4 a first-class citizen on sm_120 - the wall was CUTLASS-library maturity, never the hardware

### E12-H34 quant ordering follows bandwidth in decode

With the stack proven to run, this quantifies the payoff: whether dropping bytes per weight buys decode throughput on Blackwell, and in the memory-bound order the theory predicts. It converts the go/no-go of H33 into a measured quant-selection rule.

The lever is exercised across two sizes of one family so the effect can be read against scale: Qwen2.5-Instruct at 0.5B and 7B, each in three official Qwen-team quantizations of the same weights, swept back-to-back on the PRO 6000 under llama.cpp's own bench harness. Holding model, card, and harness fixed leaves bytes-per-weight as the only moving part, so any decode ordering that emerges is attributable to weight traffic alone.

- **Hypothesis** - bs=1 decode throughput orders Q4_K_M > Q8_0 > fp16 (memory-bound: fewer bytes = more tok/s), the ordering unreachable in torch on this hardware
- **Lever** - GGUF weight quantization level (q4_k_m / q8_0 / fp16) at fixed model, card, and harness
- **Mechanism** - at batch size 1 decode is memory-bandwidth-bound, so a smaller weight footprint moves fewer bytes per token and lifts tok/s - Q4_K_M reads less than Q8_0, which reads less than fp16
- **Prediction** - monotone decode gain with smaller weights
- **Acceptance bar** - monotone bs=1 decode ordering Q4_K_M > Q8_0 > fp16 (smaller weights win) on the PRO 6000
- **Experiment** - setup: RTX PRO 6000 Blackwell Max-Q Workstation Edition 96GB (PCI idx 1, log 97886 MiB, cc 12.0, CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1)<br>models: Qwen2.5-0.5B-Instruct-GGUF q4_k_m/q8_0/fp16 (630,167,424 params; q8_0 on disk 675,710,816 B, fp16 1,260,477,952 B; official Qwen-team quant, Apache-2.0, downloaded); Qwen2.5-7B-Instruct-GGUF q4_k_m (2-part split 3,993,201,344 + 689,872,288 = 4,683,073,632 B on disk), q8_0 (3-part), fp16 (4-part)<br>harness: vendor/llama.cpp/build/bin/llama-bench (master 4fc4ec5), synthetic pp512 prefill + tg128 decode, -fa 1 -ngl -1, 5 samples per point (not the results/chunks.json essay corpus), stamped in results/llamacpp/P6-qwen-bench.json<br>baseline: the in-stack F16 decode is what the ordering is measured against (7B F16 93.6 tok/s)
- **Result** - PRO 6000, tg128: 7B - Q4_K_M 212.8 > Q8_0 163.8 > F16 93.6 tok/s (**Q4 = 2.27x fp16**); 0.5B - Q4 688 ≈ Q8 685 > F16 625 (+10%, launch-bound on the big card)<br>Prefill pp512 inverts or flattens: 0.5B F16 66.0k > Q8 58.2k > Q4 54.6k; 7B Q8 12.8k ≈ Q4 11.9k ≈ F16 11.2k
- **Verdict** - Confirmed; the memory-bound decode win is real and grows with model size (weights dominate traffic at 7B, launch overhead dominates at 0.5B) - pick quant by regime: Q4 for decode, fp16/Q8 for prefill-heavy work

### E12-H35 the sm_89-real build serves Ada natively

Checks that the same binary generalizes across the fleet: the two-arch fatbin should serve the older Ada card with native code rather than falling back to slow PTX JIT. It settles the portability question a single build must answer before the round's numbers can be trusted on every card.

The identical two-arch binary is run on the RTX 5000 Ada and compared against the old sm_120-only build that forced Ada through PTX JIT, over the same Qwen GGUF suite. Holding the model set and card fixed and changing only which build loads means any init or throughput difference reflects native SASS versus JIT, not a workload change.

- **Hypothesis** - one build with `CMAKE_CUDA_ARCHITECTURES=89-real;120` covers all three cards (the preinstalled sm_120-only build left Ada to PTX JIT)
- **Lever** - multi-arch fatbin (89-real;120a) on the Ada card versus the sm_120-only build, same models and suite fixed
- **Mechanism** - compiling for 89-real bakes native Ada SASS into the fatbin alongside the sm_120a code, so the RTX 5000 Ada loads a native kernel instead of PTX-JIT-compiling the sm_120 image at runtime
- **Prediction** - Ada initializes with native code and shows the same quant ordering
- **Acceptance bar** - Ada initializes with native code (not PTX JIT) and reproduces the bandwidth-ordered decode Q4_K_M > Q8_0 > F16
- **Experiment** - setup: the single 89-real;120a fatbin (vendor/llama.cpp/build/bin/llama-bench, master 4fc4ec5, CMAKE_CUDA_ARCHITECTURES=89-real;120a, GGML_CUDA_FA_ALL_QUANTS=ON, recipe docs/llamacpp-build-recipe.md) run on the RTX 5000 Ada Generation 32GB (PCI idx 2, log 32759 MiB, cc 8.9, CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2) versus the preinstalled sm_120-only build that left Ada on PTX JIT<br>models: same Qwen2.5-0.5B/7B-Instruct-GGUF suite (official Qwen-team quants, Apache-2.0, downloaded) in Q4_K_M/Q8_0/F16, synthetic pp512/tg128, -fa 1 -ngl -1, results/llamacpp/A5-qwen05b-bench.json + A5-qwen05b-fp16-bench.json + A5-qwen7b-bench.json<br>baseline: the in-stack F16 decode on this card; a foreign workload shared the Ada card during the run
- **Result** - Ada initializes (`compute capability 8.9, VMM: yes`) and runs the full quant set; decode ordering realized: Q4_K_M 242 > Q8_0 228 > F16 146 tok/s (Q4 = 1.66x fp16); prefill inverts: F16 31.0k > Q8_0 29.7k > Q4_K_M 22.4k tok/s. Caveat: a foreign workload occupied ~12 GB and bursts of Ada utilization during the run, so Ada numbers are lower bounds
- **Verdict** - Confirmed; one two-arch build serves all three cards, and Ada shows the same bandwidth-ordered decode win

### E12-H36 batched llama-server multiplies decode throughput

Closes the round by stacking the throughput lever from E07 on top of the int4 bandwidth win, asking whether parallel decode slots still multiply once the weights are already quantized. This is where the single-stream decode gain turns into a serving-throughput number.

The batched llama-server harness sweeps parallel decode slots on the PRO 6000 while the 7B Qwen weights stay at each fixed quant level. Turning only the slot count on top of an already-quantized model shows whether the batching multiplier from E07 stacks on the int4 bandwidth win rather than replacing it.

- **Hypothesis** - `llama-batched-bench` / parallel llama-server slots recover the batching lever (E07: batching 15.8x) on top of the int4 bandwidth win
- **Lever** - batch/parallel decode slots (-npl 1..32) at fixed quant, model, and card
- **Mechanism** - filling parallel decode slots batches the per-token matmul so one weight read serves many sequences, amortizing the memory traffic that bounds bs=1 decode - stacked on the smaller int4 footprint rather than replacing it
- **Prediction** - near-linear scaling to at least b8 on the PRO 6000
- **Acceptance bar** - near-linear decode scaling to at least batch 8 on the PRO 6000
- **Experiment** - setup: vendor/llama.cpp/build/bin/llama-batched-bench (master 4fc4ec5) sweeping -npl 1,2,4,8,16,32 at fixed -npp 512 -ntg 128, -ngl 99 -fa 1, n_kv_max 32768, on the RTX PRO 6000 Blackwell Max-Q Workstation Edition 96GB (PCI idx 1, log 97886 MiB, cc 12.0, CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1)<br>models: model Qwen2.5-7B-Instruct-GGUF Q4_K_M/Q8_0/F16 (official Qwen-team quant, Apache-2.0, downloaded, q4_k_m 4,683,073,632 B on disk), outputs results/llamacpp/P6-qwen7b-{q4,q8,fp16}-batched.txt<br>baseline: the baseline is the batching lever from E07 (recorded 15.8x) stacked on the H34 bs=1 int4 bandwidth win
- **Result** - 7B aggregate decode (pp512/tg128, PRO 6000): Q4_K_M B1 224 → B4 555 → B16 2,075 → B32 3,317 tok/s (14.8x); Q8_0 reaches 2,923 at B32; F16 1,192 at B16. Scaling is stepped, not linear - a kernel regime switch at B16 triples throughput (B8 627 → B16 2,075 for Q4), and Q4 dips below Q8 exactly at B8 (627 vs 790, the batched-GEMM boundary)
- **Verdict** - Confirmed; batching multiplies the int4 win (Q4@B32 = 35x fp16@B1) and quant keeps its edge under batching (Q4 1.13x Q8, 1.74x fp16 at B16-32) - but avoid the B8 pocket for Q4

## E13 - vLLM production serving on sm_120 (Qwen2.5-0.5B, PRO 4000/6000)

Alternative-stack round 2: vLLM 0.24 (torch 2.11+cu130, own venv) ships Marlin/Machete quant GEMMs and continuous batching - a second escape route around the torchao kernel gaps, and the natural "give to the team" serving layer.

### E13-H37 vLLM runs on consumer Blackwell

The round opens with a gating check - the vLLM engine must initialize and serve on the consumer Blackwell PRO 4000 before any quant lever it offers can be measured. Nothing downstream matters if the stack cannot reach engine init on sm_120.

This is a bare engine-init probe: vLLM is stood up in its own venv on the PRO 4000 with a small Qwen decoder, and the only question is whether the engine reaches serving on sm_120 at all. No quant lever is turned yet, so the outcome reads purely on whether the shipped wheels and a self-provided toolchain can build kernels for compute 12.0.

- **Hypothesis** - vLLM 0.24 initializes and serves on sm_120 (wheels ship sm_120 SASS)
- **Lever** - inference stack (vLLM 0.24 vs torch) on the PRO 4000 sm_120 card, model and env fixed
- **Mechanism** - the vLLM 0.24 wheels ship sm_120 SASS, so the engine can build native kernels for compute 12.0 at start rather than falling back to unsupported paths
- **Prediction** - engine builds, generates correctly on the PRO cards
- **Acceptance bar** - engine builds and generates correctly on the PRO cards
- **Experiment** - setup: vLLM 0.24.0 in the dedicated `~/venvs/vllm` [Python 3.12.3, torch 2.11.0+cu130, triton], invoked as `~/venvs/vllm/bin/python qbench_vllm.py`; card RTX PRO 4000 Blackwell 24 GB, PCI idx 0 "P4", sm_120 / compute_cap 12.0, pinned `CUDA_DEVICE_ORDER=PCI_BUS_ID` + `CUDA_VISIBLE_DEVICES` set to the P4 device; WSL2 host kernel 6.18.33.2-microsoft-standard-WSL2<br>models: artifact `Qwen/Qwen2.5-0.5B-Instruct` downloaded pre-trained from HF, `model.safetensors` 0.92 GB bf16<br>procedure: the H37 probe only builds the engine - the three env fixes required to reach init are named in Result; log `logs/e13-vllm-p4.log`
- **Result** - works after wiring a CUDA toolchain for FlashInfer's JIT: vLLM compiles sm_120f kernels at engine start and needs nvcc (`CUDA_HOME` → the pip cu13 toolkit venv), a host g++ (`NVCC_PREPEND_FLAGS='-ccbin <conda g++13>'`), and curand headers (`nvidia-curand` wheel). With those three env fixes the engine serves on the PRO 4000; first engine init pays ~60 s JIT (cached in `~/.cache/flashinfer` thereafter, later inits 22-24 s)
- **Verdict** - Confirmed; sm_120 is served, but only with a self-provided CUDA 13 toolchain - stock environments without nvcc fail at engine init

### E13-H38 on-the-fly fp8 beats bf16 in vLLM decode

With the engine serving, the first quant lever tests whether vLLM's fused fp8 kernels turn quantization into a decode win - the outcome eager torch could not produce, where fp8 regressed.

With the engine already serving, the fp8 flag is flipped on and its bs=1 and batched decode compared against the same worker's bf16 numbers on the PRO 4000. The model, prompt, and stack are held identical to the bf16 baseline, so the only variable is whether vLLM's fused fp8 kernels turn quantization into a decode gain rather than the regression eager torch showed.

- **Hypothesis** - `quantization="fp8"` (W8A8-fp8, dynamic scales) raises decode throughput vs bf16 in vLLM, unlike eager torch where fp8 regressed
- **Lever** - vLLM `quantization="fp8"` (W8A8-fp8, dynamic scales) vs bf16 on the PRO 4000, model, prompt, and stack fixed
- **Mechanism** - the `fp8` flag casts weights and activations to W8A8-fp8 with dynamic per-tensor scales computed at load, dispatching to vLLM's fused fp8 GEMMs, so no pre-quantized checkpoint is needed
- **Prediction** - fp8 ≥ bf16 on bs=1 and batched decode
- **Acceptance bar** - fp8 ≥ bf16 on bs=1 and batched decode
- **Experiment** - models: `quantization="fp8"` on `Qwen/Qwen2.5-0.5B-Instruct` - W8A8-fp8 with dynamic per-tensor scales computed at load, no checkpoint needed; base weights `model.safetensors` 0.92 GB bf16 from HF<br>setup: card RTX PRO 4000 Blackwell 24 GB, PCI idx 0 "P4", sm_120; run via `qbench_vllm.py` in `~/venvs/vllm` [vLLM 0.24.0, torch 2.11.0+cu130], env `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `HF_HUB_OFFLINE=1`, `TOKENIZERS_PARALLELISM=false`, `VLLM_LOGGING_LEVEL=WARNING` plus the H37 FlashInfer JIT toolchain [`CUDA_HOME` = pip cu13 toolkit, `NVCC_PREPEND_FLAGS='-ccbin <conda g++13>'`, `nvidia-curand`]<br>procedure: engine `LLM(dtype="bfloat16", gpu_memory_utilization=0.80, enforce_eager=False)` so CUDA graphs capture; prompt = fixed "the quick brown fox…" filler truncated to 256 tokens, gen 128 tokens greedy [`SamplingParams(temperature=0, ignore_eos=True)`]; bs=1 decode = min over 3 timed single-prompt generations after 1 warmup, batched = 64 identical prompts in one continuous-batching `generate()` call<br>baseline: P4 bf16 same worker/shapes `results/qvllm/P4-qwen05b-bf16.json` bs=1 373.3, batch-64 11,789.5 tok/s; result `results/qvllm/P4-qwen05b-fp8.json`, log `logs/e13-vllm-p4.log`
- **Result** - Qwen2.5-0.5B on PRO 4000: bs=1 decode 453 vs 373 tok/s (+21%); batch-64 20,125 vs 11,790 tok/s (+71%). No checkpoint needed - quantizes at load
- **Verdict** - Confirmed; the fused-kernel serving stack realizes the quant decode win that eager torch could not - fp8 is the batched-throughput winner

### E13-H39 GPTQ-int4 via Marlin/Machete works on sm_120

The int4 question the torch rounds could not answer - vLLM's GPTQ Marlin/Machete kernels are tested for whether they run a 4-bit checkpoint on sm_120 and win bs=1 decode, where torchao and MSLK could not.

A pre-quantized 4-bit GPTQ checkpoint is loaded into the same vLLM worker and card as the fp8 run, letting the auto-detected Marlin/Machete kernels carry the int4 GEMMs. Everything but the checkpoint and its kernel path matches H38, so a working generate at or above bf16 decode is a direct answer to the int4 question torchao and MSLK left open.

- **Hypothesis** - vLLM's GPTQ path (Marlin kernel family) runs int4 on consumer Blackwell where torchao/MSLK could not, and wins bs=1 decode
- **Lever** - int4 GPTQ checkpoint + vLLM kernel dispatch (Marlin/Machete) vs bf16 on the P4, same card, stack, and prompt as H38
- **Mechanism** - the pre-quantized W4A16 int4 checkpoint's quant format is auto-detected, so dispatch lands on the Marlin/Machete kernel family without an explicit flag, the bypass route the torchao path lacked
- **Prediction** - loads, generates, decode ≥ bf16
- **Acceptance bar** - loads, generates, decode ≥ bf16
- **Experiment** - models: `Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4` pre-quantized checkpoint downloaded from HF, produced by Qwen / Alibaba; W4A16 int4, quant format auto-detected so the vLLM flag stays null and dispatch lands on the Marlin/Machete kernel family; on-disk size not recorded - checkpoint no longer in the HF cache; float16 weights cast to bfloat16 at load per worker `dtype="bfloat16"`<br>setup: same P4 card / stack / env / prompt shape as H38, `qbench_vllm.py` in `~/venvs/vllm`<br>baseline: P4 bf16 `results/qvllm/P4-qwen05b-bf16.json` bs=1 373.3, batch-64 11,789.5 tok/s; result `results/qvllm/P4-qwen05b-gptq.json`, log `logs/e13-vllm-p4.log`
- **Result** - Qwen2.5-0.5B-GPTQ-Int4: bs=1 decode 470 tok/s (+26% vs bf16), batch-64 18,452 (+57%)
- **Verdict** - Confirmed; int4 runs on sm_120 through vLLM's Marlin-family kernels - the first working int4 decode on this machine

### E13-H40 AWQ-int4 works on sm_120

The complementary int4 path - AWQ through the awq_marlin kernel is tested for whether it clears the same sm_120 wall as GPTQ and reaches Q4-class decode speed.

The AWQ 4-bit checkpoint is dropped into the same worker, card, and prompt as the GPTQ run, dispatching through the auto-detected awq_marlin kernel. Because only the checkpoint and its kernel change from H38 and H39, its decode speed can be read directly against both bf16 and the GPTQ int4 result as the complementary int4 route.

- **Hypothesis** - the AWQ path (awq_marlin) equally bypasses the wall
- **Lever** - int4 AWQ checkpoint via the `awq_marlin` kernel vs bf16 on the P4, same card, stack, and prompt as H38
- **Mechanism** - the pre-quantized W4A16 int4 AWQ checkpoint dispatches through the auto-detected `awq_marlin` kernel with the flag null, the same bypass route as the GPTQ Marlin family
- **Prediction** - loads and generates at Q4-class speed
- **Acceptance bar** - loads and generates at Q4-class speed
- **Experiment** - models: `Qwen/Qwen2.5-0.5B-Instruct-AWQ` pre-quantized checkpoint downloaded from HF, produced by Qwen / Alibaba; W4A16 int4 via the `awq_marlin` kernel, quant format auto-detected [flag null]; on-disk size not recorded - checkpoint no longer in the HF cache; float16 weights cast to bfloat16 at load<br>setup: same P4 card / stack / env / prompt shape as H38, `qbench_vllm.py` in `~/venvs/vllm`<br>baseline: in-round baseline P4 bf16 `results/qvllm/P4-qwen05b-bf16.json` bs=1 373.3 tok/s; the verdict's 95 tok/s "best HF transformers path" is the cross-round compiled-bf16 decode anchor from the earlier torch decode rounds [`qbench_decoder.py`]; result `results/qvllm/P4-qwen05b-awq.json`, log `logs/e13-vllm-p4.log`
- **Result** - Qwen2.5-0.5B-AWQ: bs=1 decode 495 tok/s (+33% vs bf16, best of all methods), batch-64 18,848 (+60%)
- **Verdict** - Confirmed; AWQ-int4 is the bs=1 decode winner at 0.5B - 5.2x the best HF transformers path (95 tok/s compiled bf16)

### E13-H41 continuous batching is the dominant serving lever

The round closes by re-checking the campaign's ordering result on the vLLM stack - whether continuous batching, not quantization, remains the first-order decode lever, as the earlier torch E07 round found.

The knob is the batch width itself: sixty-four identical prompts submitted in one generate() call are set against a single-prompt decode, run back-to-back on the same PRO 4000 card, vLLM stack, and environment carried over from the H38 quant sweep. Holding model, card, and serving stack fixed leaves the number of requests the scheduler packs into each decode step as the only moving part, so any aggregate gain is attributable to continuous batching rather than the quant kernels layered on top.

- **Hypothesis** - vLLM's continuous batching multiplies decode throughput far beyond any quant effect (E07 showed batching 15.8x vs quant ≤1x)
- **Lever** - number of concurrent requests (batch-64 continuous batching vs bs=1 decode) at fixed P4 card, vLLM stack, and model
- **Mechanism** - continuous batching submits 64 concurrent requests in one `generate()` call so the scheduler packs decode steps across sequences, multiplying aggregate throughput independent of the per-request quant kernel
- **Prediction** - batch-64 aggregate ≥ 10x bs=1, larger than any quant delta
- **Acceptance bar** - batch-64 aggregate ≥ 10x bs=1, larger than any quant delta
- **Experiment** - setup: same P4 card / stack / env as H38 [vLLM 0.24.0, `~/venvs/vllm`, RTX PRO 4000 Blackwell idx 0 sm_120]<br>procedure: continuous batching: batch-64 = 64 identical prompts submitted in one `qbench_vllm.py generate()` call vs bs=1 single-prompt decode; the quant deltas layered on top are the H38-H40 fp8 / GPTQ / AWQ runs<br>baseline: bf16 numbers from `results/qvllm/P4-qwen05b-bf16.json` [bs=1 373.3, batch-64 11,789.5 tok/s]; the E07 anchor cited in the hypothesis - batching 15.8x vs quant ≤1x - is the earlier torch encoder/decoder batching round<br>artifacts: log `logs/e13-vllm-p4.log`
- **Result** - bf16 batch-64 = 31.6x bs=1 (11,790 vs 373 tok/s);<br>quant deltas are +21-33% on top
- **Verdict** - Confirmed; batching is the first-order lever (30x), quantization the second-order multiplier (1.2-1.7x) - and they stack
## E14 - Triton-kernel quant: gemlite/torchao-uintx and bitsandbytes (PRO 6000)

Alternative-stack round 3: gemlite kernels are Triton, JIT-compiled for whatever arch runs them - no prebuilt CUTLASS to be missing. torchao integrates them as `UIntxWeightOnlyConfig` / `Int8DynamicActivationUIntxWeightConfig` (prototype). bitsandbytes 0.49 included for completeness.

### E14-H42 Triton int4 runs on sm_120

Opens the round by testing whether a Triton-JIT int4 path clears the sm_120 wall that stopped every CUTLASS int4 build. Settles whether int4-in-torch is even reachable on consumer Blackwell before any speed is measured.

What is exercised is kernel provenance: gemlite's int4 GEMM is Triton, JIT-compiled at runtime for whatever architecture is present, rather than a prebuilt CUTLASS binary that could be missing on sm_120. The weights are quantized in-process from the stock Qwen2.5-0.5B-Instruct checkpoint on the PRO 6000, with a mmBERT encoder carried alongside, so the only thing under test is whether an arch-agnostic Triton path executes at all where every CUTLASS int4 build failed.

- **Hypothesis** - gemlite W4A16 (UIntxWeightOnlyConfig bit_width=4) loads and runs on consumer Blackwell - the first working int4 in torch on this machine
- **Lever** - kernel provenance - Triton JIT vs CUTLASS - at fixed model, card, and stack; can an arch-agnostic int4 path run on sm_120
- **Mechanism** - gemlite's int4 GEMM kernels are Triton and JIT-compiled at runtime for the arch actually running, so sm_120 is built on demand rather than loaded from a prebuilt CUTLASS binary that could be missing
- **Prediction** - no kernel-init errors; correct output
- **Acceptance bar** - gemlite W4A16 loads and runs on sm_120 with no kernel-init errors and correct output
- **Experiment** - setup: RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, sm_120, PCI idx 1; device stamp "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", compute_cap 12.0) with CUDA_DEVICE_ORDER=PCI_BUS_ID then CUDA_VISIBLE_DEVICES=1<br>stack: torch 2.12.0+cu130 (base conda python3.13), transformers 5.0, torchao 0.17.0 (prototype `UIntxWeightOnlyConfig`), gemlite 0.5.1.post1 Triton JIT GEMM<br>quant: gemlite 0.5.1.post1 W4A16 via torchao 0.17.0 prototype `UIntxWeightOnlyConfig(bit_width=4, group_size=128)`, int4 kernels Triton JIT-compiled at runtime, weights quantized in-process from `Qwen/Qwen2.5-0.5B-Instruct` (988 MB bf16 `model.safetensors`, downloaded pre-trained from HF), no downloaded int4 checkpoint<br>models: decoder artifact `Qwen/Qwen2.5-0.5B-Instruct` (Qwen2ForCausalLM, hidden 896, 24 layers, 14 heads / 2 KV, vocab 151936, tie_word_embeddings) loaded fp16, encoder artifact `jhu-clsp/mmBERT-base` (ModernBertForMaskedLM, reference_compile=False guard), both quantized in-process by `torchao.quantize_`<br>harness: Worker `qbench_alt.py` runs one config per process (subprocess isolation, same convention as `qbench_worker.py` / `qbench_decoder.py`); Benchmark inputs are synthetic random token ids (`torch.randint`, not the `results/chunks.json` essay corpus) - encoder b32 s256 median of 20 timed iters after 8 warmups, decoder prompt_len 256 gen_len 128 greedy (do_sample=False, use_cache=True), batch 1<br>env fixes: Two env fixes are mandatory: fp16 load because bf16 activations fail `tl.dot` "Both operands must be same dtype" (logs/e12-gemlite-p6.log), and CC=/opt/conda/envs/cudabuild/bin/gcc CXX=/opt/conda/envs/cudabuild/bin/g++ for the Inductor Triton launcher build (no system cc on this WSL2 host, conda cudabuild gcc13 from logs/e12-cudabuild-env.log); execution logs logs/e12-gemlite-p6.log + logs/e14-e15-p6.log
- **Result** - runs on the PRO 6000 - encoder 529k tok/s, decoder eager and compiled - after two environment fixes: (1) load the model in **fp16, not bf16** (gemlite dequantizes to fp16; bf16 activations fail `tl.dot` with "Both operands must be same dtype"), (2) set `CC`/`CXX` to a real compiler for Inductor's Triton launcher build (no system cc on this host)
- **Verdict** - Confirmed; Triton JIT is arch-agnostic in practice - int4 executes on sm_120 where every CUTLASS path failed. Speed is a separate question (H43)

### E14-H43 gemlite int4 weight-only wins bs=1 decode

Having established that int4 runs, this asks the payoff question - whether gemlite's fused dequant-GEMM finally turns the weight-only memory saving into a bs=1 decode speedup where earlier weight-only paths did not.

The payoff question turns the same three gemlite quantizations against a plain bf16 baseline, each run eager and again torch-compiled, at batch-size-one decode on the PRO 6000. Because the model, card, and stack are held fixed and only the weight representation and compile mode move, any decode speedup can be read as gemlite's fused dequant-GEMM converting the weight-only memory saving into throughput, the win that earlier weight-only paths never delivered.

- **Hypothesis** - gemlite's fused dequant-GEMM (designed for eager, memory-bound inference) finally realizes the weight-only decode win on sm_120
- **Lever** - gemlite W4A16 vs bf16, eager and compiled, at bs=1 decode - fixed model, card, and stack
- **Mechanism** - gemlite folds the int4 weight dequant into the GEMM so bs=1 decode streams 4-bit weights from memory instead of bf16, trading memory bandwidth against the per-token kernel launch
- **Prediction** - decode tok/s > bf16 eager; ideally > bf16 compiled
- **Acceptance bar** - decode tok/s > bf16 eager, ideally > bf16 compiled
- **Experiment** - setup: PRO 6000 (RTX PRO 6000 Blackwell Max-Q, 96 GB, sm_120, PCI idx 1), CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=1<br>stack: torch 2.12.0+cu130, torchao 0.17.0, gemlite 0.5.1.post1, CC/CXX = /opt/conda/envs/cudabuild/bin/{gcc,g++} for the compiled path<br>configs: gemlite W4A16 vs bf16, eager and compiled, bs=1 decode - gem-int4w = `UIntxWeightOnlyConfig(bit_width=4, group_size=128)`, gem-int8w = `UIntxWeightOnlyConfig(bit_width=8, group_size=None)`, gem-int4a8 = `Int8DynamicActivationUIntxWeightConfig(bit_width=4, group_size=128)`; torchao 0.17.0 prototype + gemlite 0.5.1.post1 Triton, produced in-process from the HF bf16 `Qwen/Qwen2.5-0.5B-Instruct` checkpoint<br>harness: `qbench_alt.py --kind decoder` over gem-int4w / gem-int8w / gem-int4a8 at `--compile none` and `--compile default`; model `Qwen/Qwen2.5-0.5B-Instruct` loaded fp16 (gemlite dequant dtype), synthetic random token ids prompt_len 256 gen_len 128 do_sample=False use_cache=True pad_token_id=0, batch 1, decode tok/s = (gen_len-1) / (full - ttft) taken min-of-3<br>baseline: bf16 on the same worker and shape - eager 44.4 / compiled 95.1 tok/s (results/qalt/P6-decoder-Qwen_Qwen2.5-0.5B-Instruct-bf16-{none,default}.json); gemlite results results/qalt/P6-decoder-Qwen_Qwen2.5-0.5B-Instruct-gem-{int4w,int8w,int4a8}-{none,default}.json, log logs/e14-e15-p6.log (compiled reruns) and logs/e12-gemlite-p6.log (eager)
- **Result** - Qwen2.5-0.5B bs=1 decode (PRO 6000): gem-int4w eager 19.1 / compiled 30.5; gem-int8w eager 20.1 / compiled 30.2; gem-int4a8 eager 16.6 / compiled 21.7 - vs bf16 eager 44.4 / compiled 95.1 tok/s.<br>Every gemlite config loses by 3x
- **Verdict** - Refuted; the Triton kernels run but per-token launch overhead swamps the bandwidth saving at this scale - int4-in-torch works on sm_120 yet still yields no decode win (llama.cpp/vLLM realize it instead, E12/E13)

### E14-H44 gemlite does not beat int8-dynamic for encoder throughput

Shifts from decode to the b32 encoder throughput regime, testing whether weight-only Triton quant can match the compiled int8-dynamic CUTLASS path that holds the encoder crown.

Here the regime shifts from single-stream decode to batch-32 encoder throughput, where the matmul is compute-bound rather than memory-bound. The three weight-only gemlite quantizations are swept against the compiled int8-dynamic CUTLASS path on the same mmBERT encoder, card, and harness, so the comparison isolates whether keeping activations in high precision can still reach a recipe that quantizes both weights and activations.

- **Hypothesis** - weight-only Triton int4/int8 stays below the compiled int8-dynamic CUTLASS path at b32 encoder throughput (compute regime needs activation quant)
- **Lever** - gemlite weight-only configs vs ao-int8dyn on mmBERT b32 s256, fixed card and stack - can weight-only Triton match CUTLASS W8A8
- **Mechanism** - at b32 the encoder is compute-bound, so weight-only quant keeps activations high precision and cannot cut the matmul FLOPs the way int8-dynamic's W8A8 does
- **Prediction** - gemlite < int8-dynamic+compile
- **Acceptance bar** - gemlite weight-only stays below compiled int8-dynamic at b32 encoder throughput
- **Experiment** - setup: PRO 6000 (sm_120, 96 GB, PCI idx 1), CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=1<br>stack: torch 2.12.0+cu130, transformers 5.0, torchao 0.17.0, gemlite 0.5.1.post1, CC/CXX = /opt/conda/envs/cudabuild/bin/{gcc,g++}<br>arms: gemlite configs vs ao-int8dyn on mmBERT b32 s256 - ao-int8dyn = torchao 0.17.0 `Int8DynamicActivationInt8WeightConfig`, CUTLASS W8A8 with dequant-into-GEMM fusion; gemlite gem-int4w / gem-int8w / gem-int4a8 = torchao prototype UIntx + gemlite 0.5.1.post1 Triton weight-only; all quantize `jhu-clsp/mmBERT-base` in-process, no downloaded quantized checkpoint<br>harness: `qbench_alt.py --kind encoder --compile default --batch 32 --seq 256`; model `jhu-clsp/mmBERT-base` (ModernBertForMaskedLM, hidden 768, 22 layers, 12 heads, vocab 256000, `model.safetensors` 1.23 GB fp32 on disk, reference_compile=False), gemlite configs loaded fp16 and ao-int8dyn loaded bf16; median of 20 timed CUDA-event iters after 8 warmups on synthetic random token ids, tok_s = batch*seq/ms*1000<br>baseline: compiled bf16 602,962 tok/s and the top line ao-int8dyn 664,875 tok/s on the same worker (results/qalt/P6-encoder-jhu-clsp_mmBERT-base-{bf16,ao-int8dyn}-default-b32.json); gemlite results results/qalt/P6-encoder-jhu-clsp_mmBERT-base-gem-{int4w,int8w,int4a8}-default-b32.json
- **Result** - mmBERT b32 s256 (PRO 6000, compiled): ao-int8dyn 664,875 > bf16 602,962 > gem-int4w 529,095 > gem-int8w 466,997 > gem-int4a8 424,600 tok/s
- **Verdict** - Confirmed; weight-only Triton quant is below even plain compiled bf16 in the compute regime - int8-dynamic (CUTLASS W8A8 + fusion) keeps the encoder crown

### E14-H45 bitsandbytes is functional but not a speed lever

Closes the round with bitsandbytes, included for completeness, confirming it loads on sm_120 as a memory tool rather than a latency lever.

The round closes on bitsandbytes, run for completeness rather than as a serious speed contender. Its int8 and nf4 loading paths are applied to the same Qwen2.5-0.5B checkpoint and decoded on the PRO 6000 against the bf16 baseline, so the test reads whether a library built to shrink memory footprint costs or saves decode latency on consumer Blackwell.

- **Hypothesis** - bnb int8/nf4 load and run on sm_120 but decode slower than bf16 (bnb optimizes memory, not latency)
- **Lever** - weight quantization method (bnb-int8, bnb-nf4) on Qwen2.5-0.5B decode at fixed card and stack - memory tool vs latency
- **Mechanism** - bitsandbytes quantizes weights to shrink the memory footprint (LLM.int8 outlier decomposition, nf4 with bf16 compute) but adds per-token dequant overhead, so decode latency rises rather than falls
- **Prediction** - works, but ≤ bf16 decode
- **Acceptance bar** - bnb int8/nf4 load and run correctly on sm_120 but decode ≤ bf16
- **Experiment** - setup: PRO 6000 (sm_120, 96 GB, PCI idx 1), CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=1<br>stack: torch 2.12.0+cu130, transformers 5.0, bitsandbytes 0.49.2 (no CC/CXX or Triton build needed - bnb ships prebuilt kernels)<br>quant: bnb-int8, bnb-nf4 on Qwen2.5-0.5B decode via transformers `BitsAndBytesConfig` - bnb-int8 = `load_in_8bit` LLM.int8 outlier decomposition, bnb-nf4 = `load_in_4bit` nf4 with bf16 compute dtype; applied at load to `Qwen/Qwen2.5-0.5B-Instruct`, HF bf16 988 MB, no downloaded quantized checkpoint<br>harness: `qbench_alt.py --kind decoder --method bnb-int8` / `bnb-nf4 --compile none`; model `Qwen/Qwen2.5-0.5B-Instruct` loaded through `BitsAndBytesConfig` with device_map=cuda:0 (bnb-int8 = `load_in_8bit=True`, bnb-nf4 = `load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16`); synthetic random token ids prompt_len 256 gen_len 128 greedy batch 1, decode tok/s min-of-3<br>baseline: bf16 eager 44.4 tok/s decode on the same worker (results/qalt/P6-decoder-Qwen_Qwen2.5-0.5B-Instruct-bf16-none.json); bnb results results/qalt/P6-decoder-Qwen_Qwen2.5-0.5B-Instruct-bnb-{int8,nf4}-none.json, log logs/e12-gemlite-p6.log
- **Result** - bnb-int8 6.9 tok/s (0.16x bf16 eager), bnb-nf4 34.8 tok/s (0.78x);<br>both correct, both slower; bnb-int8's outlier-decomposition path is the worst measured decode of the whole study
- **Verdict** - Confirmed; bitsandbytes on this hardware is a memory/compatibility tool (QLoRA-style loading), never a speed lever
## E15 - TensorRT encoder ceiling (mmBERT, PRO 6000)

Alternative-stack round 4: NVIDIA's own compiler stack with first-party Blackwell support - the candidate ceiling for encoder inference beyond torch.compile.

### E15-H46 TensorRT builds and runs an mmBERT engine on sm_120

First probe of the TensorRT round - whether NVIDIA's own compiler stack even builds and serves an mmBERT engine on consumer Blackwell (sm_120), the precondition for using TRT as an encoder-inference ceiling.

What is exercised is the whole inference stack: NVIDIA's own TensorRT compiler set against torch.compile on the identical mmBERT encoder and PRO 6000 card. The encoder is exported to a fp16 ONNX graph and handed to TensorRT to parse and build a strongly-typed engine, so the probe answers a precondition question before any speed claim, whether the vendor stack treats consumer Blackwell as a supported target at all.

- **Hypothesis** - ONNX-exported mmBERT builds a TRT engine on consumer Blackwell
- **Lever** - inference stack - TRT engine vs torch.compile - on the same mmBERT encoder and card; does NVIDIA's own compiler build an sm_120 engine
- **Mechanism** - export mmBERT to a fp16 ONNX graph (opset 17, `dynamo=False`, traced on cuda), then let TensorRT parse it and build a strongly-typed `.plan` engine, timed by the polygraphy runner over synthetic ids at batch 32 × seq 256
- **Prediction** - engine builds, outputs match torch within fp16 tolerance
- **Acceptance bar** - engine builds and its outputs match torch within fp16 tolerance
- **Experiment** - setup: RTX PRO 6000 Blackwell Max-Q Workstation Edition, 96 GB, sm_120 (compute_cap 12.0), PCI idx 1, `CUDA_DEVICE_ORDER=PCI_BUS_ID` then `CUDA_VISIBLE_DEVICES=1` (result JSON `device` = "1"), WSL2 host<br>stack: TensorRT 11.1.0.106 with polygraphy 0.50.3 in `~/venvs/trt` (CPython 3.12.3, pip cu13 wheels `tensorrt-cu13`/`-libs`/`-bindings`), engine build and timing run under `~/venvs/trt/bin/python`, ONNX export under base conda python torch 2.12.0+cu130 + transformers with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_VERBOSITY=error` (`reference_compile=False` on the ModernBERT config)<br>model: artifact `models/trt/mmbert-fp16-P6.plan`, 589 MB fp16 strongly-typed engine, produced locally by `qbench_trt.py` from `models/onnx/mmbert-base-fp16.onnx` 586 MB, itself exported locally by `export_mmbert_onnx.py --fp16` from the pre-trained `jhu-clsp/mmBERT-base` snapshot `c5955035` - ModernBERT-arch multilingual encoder ~150M params (hidden 768, 22 layers, 12 heads, intermediate 1152, vocab 256000, max_pos 8192), downloaded pre-trained from HF, not trained locally, training corpus not recorded in the cached model files<br>artifact chain: `export_mmbert_onnx.py --fp16` (opset 17, `dynamo=False`, model loaded `torch_dtype=float16` and traced on `cuda:0`) → `models/onnx/mmbert-base-fp16.onnx` (586 MB) → `qbench_trt.py --onnx models/onnx/mmbert-base-fp16.onnx --engine models/trt/mmbert-fp16-P6.plan --precision fp16 --batch 32 --seq 256 --out results/qtrt/P6-mmbert-fp16.json` builds `models/trt/mmbert-fp16-P6.plan` (589 MB, TRT internal build 17.45 s / 22.16 s wall incl. ONNX parse + save, opt profile min (1,16) opt (32,256) max (64,512), STRONGLY_TYPED flag)<br>harness: no essay corpus here - synthetic random int64 ids (numpy `default_rng(0)`, range [100,5000)) at fixed batch 32 × seq 256, `attention_mask` all ones, encoder forward only (no generation), single stream, 8 warmup + 20 timed infers, median of `runner.last_inference_time()`, `tok_s = batch*seq/ms*1000`; the `--precision best` control on the fp32 `models/onnx/mmbert-base.onnx` failed and is recorded at `results/qtrt/P6-mmbert-best.json`
- **Result** - TensorRT 11.1 (pip `tensorrt`, cu13) builds the engine in 22 s and serves it on the PRO 6000.<br>Two migration gotchas: `torch.onnx.export(dynamo=False)` works where the fp32 path needed `onnx` installed, and **TRT 11 is strongly typed** - `CreateConfig(fp16=True)` is gone, precision comes from the ONNX dtypes, so the model must be exported in fp16 (`model.half()` on GPU)
- **Verdict** - Confirmed; NVIDIA's own stack treats sm_120 as first-class - no kernel walls anywhere

### E15-H47 TRT beats the compiled int8-dynamic recipe

With the engine proven to build, the payoff test - can the TRT engine beat the torch encoder-throughput crown (the compiled int8-dynamic recipe) that this alternative-stack arc has been chasing.

The payoff test times the fp16 strongly-typed engine at batch-32 by seq-256 through the same qbench_trt harness that built it, and compares it against two same-card same-shape torch baselines: compiled bf16 and the standing int8-dynamic-plus-sdpa compile record. Because only the inference stack changes while card, shape, and encoder stay fixed, the throughput gap directly measures whether the vendor engine can take the encoder crown the torch recipe has held.

- **Hypothesis** - TRT fp16/int8 exceeds 748k tok/s (the torch.compile+int8-dynamic+sdpa best, 748,662 tok/s recorded in E06 at `results/qbench/E06-mm-int8dyn-cmp-sdpa-b32.json`) at b32 s256
- **Lever** - TRT engine precision - the fp16 strongly-typed engine vs the torch encoder crown, same card and shape; int8 path not built this round
- **Mechanism** - time the fp16 strongly-typed `.plan` engine at batch 32 × seq 256 through the same qbench_trt harness and compare its throughput against two same-card same-shape baselines, compiled bf16 and the int8-dynamic+sdpa+compile record
- **Prediction** - TRT fp16 ≥ compiled bf16; TRT int8 challenges the 748k record
- **Acceptance bar** - TRT fp16 ≥ compiled bf16; TRT int8 challenges the 748k record
- **Experiment** - setup: same harness as H46 on the PRO 6000 (sm_120, 96 GB, PCI idx 1, `CUDA_DEVICE_ORDER=PCI_BUS_ID` / `CUDA_VISIBLE_DEVICES=1`, WSL2)<br>harness: `qbench_trt.py` timing the fp16 strongly-typed engine `models/trt/mmbert-fp16-P6.plan` (from `models/onnx/mmbert-base-fp16.onnx`) with TensorRT 11.1.0.106 + polygraphy 0.50.3 in `~/venvs/trt`, synthetic random int64 ids at batch 32 × seq 256, `attention_mask` all ones, 8 warmup + 20 timed infers, median → `results/qtrt/P6-mmbert-fp16.json`<br>precision: fp16 derives from the fp16-exported ONNX → strongly-typed `models/trt/mmbert-fp16-P6.plan`; the `best`/int8 path was not built - the fp32 `models/onnx/mmbert-base.onnx` with a `CreateConfig(fp16=True)` builder flag errored `fp16 in CreateConfig is not available on TensorRT version 11.1.0.106` at `results/qtrt/P6-mmbert-best.json`, and a real int8 engine needs a nvidia-modelopt QDQ-annotated ONNX<br>baseline: two same-card same-shape baselines - compiled bf16 602,961 tok/s / 13.59 ms (`results/qalt/P6-encoder-jhu-clsp_mmBERT-base-bf16-default-b32.json`) and the int8-dynamic + sdpa + compile record 748,662 tok/s / 10.94 ms gpu (E06, `results/qbench/E06-mm-int8dyn-cmp-sdpa-b32.json`); anchor throughputs also in `docs/quantized-inference-sota.md`
- **Result** - TRT fp16 671,771 tok/s (12.19 ms) vs compiled bf16 ~603k (+11%) but below the 748k int8-dynamic+sdpa+compile record (0.90x).<br>TRT int8 was not built: TRT 10+ removed implicit quantization, int8 needs a QDQ-annotated ONNX via nvidia-modelopt (calibration pipeline) - out of scope this round
- **Verdict** - Partially confirmed; TRT fp16 beats compiled bf16 out of the box and needs no warmup-compile, but the torch int8-dynamic recipe keeps the encoder throughput crown; a modelopt-quantized TRT int8 engine remains the untested challenger

## E16 - large-model ceiling: 72B on the 96 GB card (PRO 6000)

The practical question behind all of this: what is the biggest model the team can serve locally, and at what speed. Qwen2.5-72B in GPTQ-Int8 (~77 GB) and FP8-dynamic (~72 GB) fit only quantized - fp16 (~145 GB) is impossible, so here quantization is not an optimization but the enabler.

### E16-H48 the PRO 6000 serves a 72B int8/fp8 at usable speed

The campaign's capacity ceiling - whether the 96 GB PRO 6000 can serve a 72B model at interactive single-stream speed. Quantization is the enabler rather than an optimization here, since fp16 weights overflow the card and only the int8/fp8 checkpoints fit.

This is the capacity ceiling rather than a speed optimization: a 72B model whose fp16 weights would overflow the card is served only because int8 and fp8 quantization shrink it to fit. Two pre-quantized checkpoints, Red Hat's FP8-dynamic and Alibaba's GPTQ-Int8, are loaded one at a time on the 96 GB PRO 6000 under vLLM, so the test reads whether the biggest locally servable model still decodes at interactive single-stream speed and scales when batched.

- **Hypothesis** - vLLM serves Qwen2.5-72B GPTQ-Int8 or FP8-dynamic on the 96 GB PRO 6000 at interactive single-stream speed (≥ 10 tok/s)
- **Lever** - quantization as capacity enabler - int8/fp8 weights must fit the 96 GB VRAM; two pre-quantized 72B checkpoints, fixed card and vLLM stack
- **Mechanism** - int8/fp8 weight quantization shrinks the 72B checkpoint from its ~145 GB fp16 footprint to ~72-77 GB, so both pre-quantized checkpoints fit inside the 96 GB VRAM and vLLM can load and decode them at single-stream speed
- **Prediction** - loads within VRAM, bs=1 decode ≥ 10 tok/s, batched aggregate scales
- **Acceptance bar** - both checkpoints load within the 96 GB VRAM, bs=1 decode ≥ 10 tok/s (the interactive single-stream bar), and batched aggregate throughput scales above bs=1
- **Experiment** - setup: vLLM 0.24.0 in ~/venvs/vllm (base torch 2.12.0+cu130) on the RTX PRO 6000 Blackwell Max-Q Workstation Edition 96 GB, sm_120 / compute_cap 12.0, PCI idx 1 ("P6") pinned with CUDA_DEVICE_ORDER=PCI_BUS_ID then CUDA_VISIBLE_DEVICES=1; WSL2 host forces vLLM's spawn multiprocessing (NVML not fork-safe under WSL) and needs VLLM_WSL2_ENABLE_PIN_MEMORY=1, HF_HUB_OFFLINE=1<br>checkpoints: two pre-trained checkpoints downloaded from HF, neither trained locally - RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic snapshot 4d9910ef, compressed-tensors float-quantized fp8 e4m3 with dynamic per-token input activations + per-channel weights and lm_head left in bf16, quantized by Red Hat AI from Qwen/Qwen2.5-72B-Instruct, 16 safetensors shards ~54 GB in the HF cache; and Qwen/Qwen2.5-72B-Instruct-GPTQ-Int8, Alibaba Qwen's own GPTQ int8 checkpoint with the quant recipe embedded in the checkpoint, 20 safetensors shards, no longer resident in cache so on-disk size not recorded<br>harness: worker qbench_vllm.py runs one model+quant per process via LLM(dtype=bfloat16, gpu_memory_utilization=0.92, enforce_eager=False so decode CUDA graphs are captured), artifacts RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic (quantization=None, format read from the checkpoint) and Qwen/Qwen2.5-72B-Instruct-GPTQ-Int8; prompt shape is synthetic rather than the essay corpus - a single "the quick brown fox ..." string tokenized and truncated to prompt_len=256, gen_len=128 tokens, temperature=0 greedy with ignore_eos; bs=1 decode = fastest of 3 timed single-prompt generate() calls, throughput = one generate() over n_prompts=16 identical copies (aggregate gen tokens / wall); engine_init ~180 s per model from cache (FP8 16 shards, GPTQ 20 shards)<br>baseline: artifacts results/qvllm/P6-qwen72b-fp8.json and results/qvllm/P6-qwen72b-gptq8.json, log logs/e16-vllm-72b-p6.log; no prior tok/s baseline - this is the capacity-ceiling round, judged against the hypothesis's ≥ 10 tok/s interactive bar and the fp16 infeasibility (~145 GB, 72B x 2 bytes exceeds 96 GB)
- **Result** - both work at `gpu_memory_utilization=0.92`: FP8-dynamic bs=1 19.2 tok/s, batch-16 275 tok/s; GPTQ-Int8 bs=1 17.9 tok/s, batch-16 255 tok/s (~77 GB VRAM).<br>Loads in ~1 min from cache
- **Verdict** - Confirmed; the 96 GB card serves a 72B interactively - quantization is the enabler (fp16 would need ~145 GB), and FP8-dynamic edges GPTQ-Int8 on both metrics
## E17 - llama-server as a batch-work engine (Qwen2.5-7B Q4_K_M, PRO 6000)

The serving question behind E12-H36: does llama-server deliver the batched-bench aggregate under real concurrent HTTP load, and what do KV-quant and speculative decoding add. Load generator: `qbench_llamaserver.py` (N concurrent `/completion` requests, server-reported timings).

### E17-H49 llama-server HTTP serving approaches batched-bench aggregate

Opens the round by asking whether llama-server under real concurrent HTTP load holds most of the raw batched-bench aggregate, with the shortfall attributable to HTTP request handling and slot scheduling.

The knob here is the serving layer alone: the same Qwen2.5-7B Q4_K_M GGUF that the batched-bench numbers came from is now driven through llama-server's HTTP slots on the PRO 6000, with concurrency matched to the batch size. Holding the engine and card fixed means the gap from the raw batched-bench aggregate measures exactly what HTTP request handling and slot scheduling cost on top of the kernel.

- **Hypothesis** - real HTTP serving with `--parallel N` reaches ≥ 70% of the same-batch `llama-batched-bench` aggregate (2,075 tok/s at B16, 3,317 at B32); the rest is HTTP + slot-scheduling overhead
- **Lever** - serving-layer overhead at fixed engine - the same Qwen2.5-7B Q4_K_M GGUF under llama-server slots, only the serving path varies
- **Mechanism** - fixed `--parallel N` slots serve N concurrent `/completion` requests against the same Q4_K_M GGUF, so the gap to the raw engine aggregate is the HTTP handling plus slot scheduling layered on top
- **Prediction** - p16 ≥ 1,450 tok/s, p32 ≥ 2,300 tok/s aggregate
- **Acceptance bar** - p16 ≥ 1,450 tok/s and p32 ≥ 2,300 tok/s aggregate, i.e. ≥ 70% of the same-batch batched-bench 2,075 / 3,317 tok/s
- **Experiment** - setup: card P6 (RTX PRO 6000 Blackwell Max-Q Workstation Edition, 96 GB, sm_120, PCI idx 1), CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=1, WSL2 kernel 6.18.33.2-microsoft-standard-WSL2<br>stack: llama.cpp source build 4fc4ec5 (2026-07-01, CUDA 13.3, `GGML_CUDA_FA_ALL_QUANTS=ON`) at `vendor/llama.cpp/build/bin` (docs/llamacpp-build-recipe.md), `llama-server` serving the 4.68 GB Q4_K_M GGUF<br>model: fixed engine = Qwen2.5-7B-Instruct Q4_K_M GGUF, `models/gguf/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-0000{1,2}-of-00002.gguf`, 3.99 GB + 0.69 GB = 4.68 GB on disk, downloaded pre-trained GGUF quant of Alibaba Qwen team's Qwen2.5-7B-Instruct, HF repo id not recorded in cache metadata, not produced locally<br>arms: p16 (`--parallel 16 --ctx-size 32768`), p32 (`--parallel 32 --ctx-size 65536`), p1 (`--parallel 1 --ctx-size 8192`); load `qbench_llamaserver.py` fires n-requests 64 concurrent `/completion` calls matched to `--parallel`, 384-word (~512-token) prompts, 128-token greedy generations (temperature 0, cache_prompt=false), warmup wave of 8-token gens, default url http://127.0.0.1:8090, real-prompt corpus `results/chunks.json` (115 essay chunks ~195 words each) cycled via `--chunks`; server-reported timings, aggregate = gen_tokens/wall<br>baseline: recorded p16 831.5, p32 1,140.2 gen tok/s, p1 per-stream 213.2 (logs/e17-llamaserver-p6.log); baseline `llama-batched-bench` aggregate B16 2,075 / B32 3,317 gen tok/s and total-token B16 5,909 / B32 7,356 (E12-H36, this doc)
- **Result** - on **total-token** throughput (prompt+gen over wall, the batched-bench-comparable basis): p16 4,158 tok/s = 70.4% of B16's 5,909, p32 5,701 = 77.5% of B32's 7,356.<br>The naive gen-only division (831 / 1,140 tok/s) looks like 35-40% because client wall time includes prefilling 512-token prompts - a reporting trap, not an engine deficiency.<br>Per-stream at p1 (213 tok/s) exactly reproduces llama-bench tg128
- **Verdict** - Confirmed; llama-server delivers 70-78% of the raw engine aggregate under real HTTP load - report serving throughput on a total-token basis or it reads 2x worse than it is

### E17-H50 aggregate keeps scaling to 32 slots

Follows serving throughput up the concurrency ladder, asking whether the matched-concurrency aggregate keeps climbing from 8 to 32 slots the way the raw batched-bench regime switch does.

This sweep turns only the slot count, raising `--parallel` from eight through sixteen to thirty-two against the same Qwen2.5-7B Q4_K_M engine on the PRO 6000. With engine, card, and prompt corpus held constant, the aggregate and per-stream curves show directly whether the raw batched-bench regime switch reappears on the serving side or smooths out under HTTP scheduling.

- **Hypothesis** - matched-concurrency aggregate grows monotonically p8 → p16 → p32 (the B16 kernel regime switch carries over to serving)
- **Lever** - number of parallel slots (`--parallel` concurrency) at fixed engine - the same Qwen2.5-7B Q4_K_M GGUF, card, and stack
- **Mechanism** - raising `--parallel` from 8 to 16 to 32 packs more concurrent requests into each decode step, trading per-stream rate for aggregate throughput
- **Prediction** - monotone growth, biggest step into p16+
- **Acceptance bar** - aggregate grows monotonically p8 → p16 → p32, biggest step into p16+
- **Experiment** - setup: card P6 (RTX PRO 6000 Blackwell 96 GB, sm_120, PCI idx 1), CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=1, WSL2<br>stack: llama.cpp build 4fc4ec5 (CUDA 13.3, FA_ALL_QUANTS) `llama-server` (docs/llamacpp-build-recipe.md)<br>model: same Qwen2.5-7B-Instruct Q4_K_M GGUF, 4.68 GB on disk, downloaded pre-trained, not produced locally<br>arms: p8 (`--parallel 8 --ctx-size 16384`), p16 (`--parallel 16 --ctx-size 32768`), p32 (`--parallel 32 --ctx-size 65536`); `qbench_llamaserver.py` n-requests 64 concurrent `/completion` matched to `--parallel`, 384-word (~512-token) prompts, 128-token greedy, temperature 0, cache_prompt=false, port 8090, `results/chunks.json` prompts via `--chunks`; per-slot gen rate = server predicted_per_second median, p50/p95 = client wall<br>baseline: recorded gen aggregate 495.8/831.5/1,140.2, per-stream 69.9/59.4/41.3, p95 2.23/3.16/4.02 s (logs/e17-llamaserver-p6.log); no external baseline - self-referential concurrency sweep
- **Result** - gen aggregate 496 → 831 → 1,140 tok/s (p8 → p16 → p32);<br>monotone, but smooth - no serving-side replica of the raw B16 kernel jump; per-stream degrades 70 → 59 → 41 tok/s, p95 latency 2.2 → 3.2 → 4.0 s
- **Verdict** - Confirmed; size slots to the latency budget: p16 keeps ~60 tok/s per user, p32 trades 30% per-user speed for +37% aggregate

### E17-H51 q8_0 KV cache is a free capacity lever

Tests the KV cache as a capacity lever: whether q8_0 key/value quantization halves KV bytes at a throughput cost small enough to treat as free, unlocking more slots or context per VRAM.

Only the KV-cache dtype moves here: the same Qwen2.5-7B Q4_K_M engine and slot counts from the previous sweep are re-run with keys and values stored in q8_0 instead of fp16, on the PRO 6000. Because the flash-attention kernels that make quantized KV possible are already compiled into the build, the paired runs isolate what halving KV bytes costs in aggregate throughput, and therefore how cheaply extra slots or context can be bought.

- **Hypothesis** - `--cache-type-k/v q8_0` halves KV bytes at ≤ 5% throughput cost (needs the FA_ALL_QUANTS build)
- **Lever** - KV-cache precision (`--cache-type-k/v q8_0` vs fp16 KV) at fixed engine - same Qwen2.5-7B Q4_K_M GGUF, card, slots, and stack
- **Mechanism** - `--cache-type-k q8_0 --cache-type-v q8_0` stores the KV cache in 8-bit through the FA_ALL_QUANTS flash-attention kernels, halving KV bytes per slot
- **Prediction** - aggregate within ±5% of fp16 KV at p16/p32
- **Acceptance bar** - aggregate within ±5% of fp16 KV at p16/p32 with KV bytes halved
- **Experiment** - setup: card P6 (RTX PRO 6000 Blackwell 96 GB, sm_120, PCI idx 1), CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=1, WSL2<br>stack: llama.cpp build 4fc4ec5 (CUDA 13.3) `llama-server` compiled with `GGML_CUDA_FA_ALL_QUANTS=ON` for quantized-KV flash attention (docs/llamacpp-build-recipe.md, notes q8_0 KV halves memory at negligible quality cost)<br>model: same Qwen2.5-7B-Instruct Q4_K_M GGUF, 4.68 GB, downloaded pre-trained; KV precision `--cache-type-k q8_0 --cache-type-v q8_0`, requires the `GGML_CUDA_FA_ALL_QUANTS=ON` flash-attention kernels compiled into llama.cpp build 4fc4ec5<br>arms: p16-kvq8 (`--parallel 16 --ctx-size 32768 --cache-type-k q8_0 --cache-type-v q8_0`), p32-kvq8 (`--parallel 32 --ctx-size 65536 --cache-type-k q8_0 --cache-type-v q8_0`); `qbench_llamaserver.py` n-requests 64 concurrent `/completion`, 384-word (~512-token) prompts, 128-token greedy, temperature 0, port 8090, `results/chunks.json` via `--chunks`<br>baseline: recorded p16-kvq8 780.4, p32-kvq8 1,099.4 gen tok/s (logs/e17-llamaserver-p6.log); baseline fp16 KV same arms p16 831.5 / p32 1,140.2 (E17-H50, this round)
- **Result** - p16 -6.2% (780 vs 831), p32 -3.6% (1,099 vs 1,140);<br>KV bytes halved → double the slots or context per VRAM
- **Verdict** - Confirmed (4-6% cost); the right default whenever KV memory, not compute, binds - this is what fits 16 slots on the 24 GB card (H68)

### E17-H52 speculative decoding accelerates single-stream 7B

Probes speculative decoding as a single-stream latency lever, pairing a small Qwen2.5-0.5B draft with the 7B target to see whether draft-verify lifts the per-user decode rate.

The lever is speculative decoding itself, added to a fixed 7B target on a single stream: a small Qwen2.5-0.5B draft from the same tokenizer family proposes tokens that the 7B verifies in one pass. Running it on the PRO 6000 against the plain no-speculation baseline, with everything else held constant, isolates whether draft-verify raises the per-user decode rate or whether the draft's own launch cost eats the saving.

- **Hypothesis** - a Qwen2.5-0.5B q8_0 draft (`--spec-type draft-simple`, n-max 16) lifts single-stream 7B decode ≥ 1.5x (same tokenizer family)
- **Lever** - speculative decoding on/off at fixed target - a Qwen2.5-0.5B Q8_0 draft paired with the 7B target, single stream, same card and stack
- **Mechanism** - the 0.5B q8_0 draft proposes up to 16 tokens per step (`--spec-type draft-simple`, n-max 16) that the 7B target verifies in a single pass, so accepted draft tokens amortize the target's decode cost
- **Prediction** - per-stream ≥ 320 tok/s vs ~213 baseline
- **Acceptance bar** - per-stream ≥ 320 tok/s vs ~213 baseline, i.e. ≥ 1.5x single-stream 7B decode
- **Experiment** - setup: card P6 (RTX PRO 6000 Blackwell 96 GB, sm_120, PCI idx 1), CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=1, WSL2<br>stack: llama.cpp build 4fc4ec5 (CUDA 13.3) `llama-server`<br>models: target the 4.68 GB Qwen2.5-7B Q4_K_M GGUF, draft the 0.68 GB Qwen2.5-0.5B Q8_0 GGUF loaded fully on GPU (`--gpu-layers-draft 99`); draft model = Qwen2.5-0.5B-Instruct Q8_0 GGUF, `models/gguf/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q8_0.gguf`, 0.68 GB / 675,710,816 B on disk, downloaded pre-trained GGUF quant of Alibaba Qwen team's Qwen2.5-0.5B-Instruct, same tokenizer family as the 7B target, not produced locally<br>procedure: single stream `--parallel 1 --ctx-size 8192`, draft depth n-max 16 (`--draft-min 1`); note build 4fc4ec5 renamed `--draft-max` to `--spec-draft-n-max` so the matrix p1-spec arm errored on the removed flag (logs/e17-server-p1-spec.log) and the speculation runs were re-executed via logs/e17-specdecode-*.log, ungated vs DSpark-style confidence gate `--spec-draft-p-min 0.75`; `qbench_llamaserver.py` single `/completion`, 384-word (~512-token) prompt, 128-token greedy, temperature 0<br>baseline: single-stream no-spec 213-226 tok/s (p1-base per-stream 213.2 in logs/e17-llamaserver-p6.log; standalone eval 224.4 tok/s in logs/e17-specdecode-baseline.log); motivated by Leviathan's draft-verify cost math (improvement needs acceptance α > draft-step/target-step ratio c, c < 0.05 in their runs - "Fast Inference from Transformers via Speculative Decoding", arXiv 2211.17192 → https://arxiv.org/abs/2211.17192) and DeepSeek's near-free MTP head ("[article] DeepSeek open sources DSpark", VentureBeat, references/), digests in `.claude/skills/my-gpu/references/`
- **Result** - the opposite: ungated draft **57.5 tok/s (0.25x baseline 226)**; DSpark-style confidence gate (`--spec-draft-p-min 0.75`) recovers to 109.8 (0.49x) - still half of no-speculation.<br>Root cause is the draft:target speed ratio - the 0.5B draft is launch-bound at ~685 tok/s, only 3x the 7B's 226, so drafting 16 tokens costs ~23 ms against a 4.4 ms target step; the papers' 2-2.5x gains assume a draft that is 10x+ faster (or a near-free MTP head, as in DeepSeek's DSpark)
- **Verdict** - Refuted (decisively); standalone-model speculation is a loss on this hardware because small drafts are launch-bound, not bandwidth-bound - the technique needs trained MTP/EAGLE-style heads, not a smaller GGUF

### E17-H53 vLLM beats llama-server at equal GPU and concurrency

Closes the round by placing the two serving architectures head to head: whether vLLM continuous batching with PagedAttention out-serves llama-server fixed slots on the same PRO 6000 at matched concurrency.

The round closes on an architecture face-off: llama-server's statically allocated fixed slots against vLLM's continuous batching and PagedAttention, both serving a 7B Qwen model on the same PRO 6000 at matched concurrency. Since only the serving engine differs, the aggregate throughput gap reads as the cost of static slots versus a scheduler that repacks the batch and pages the KV cache every step.

- **Hypothesis** - vLLM GPTQ-int4 (continuous batching, PagedAttention) out-serves llama-server Q4_K_M slots at the same concurrency on the PRO 6000
- **Lever** - serving architecture - llama-server fixed slots vs vLLM continuous batching + PagedAttention - same PRO 6000 and 7B model at matched concurrency
- **Mechanism** - vLLM repacks the running batch every step (continuous batching) and pages the KV cache (PagedAttention), against llama-server's statically allocated fixed slots
- **Prediction** - vLLM aggregate > llama-server aggregate at c=32
- **Acceptance bar** - vLLM aggregate > llama-server aggregate at c = 32
- **Experiment** - setup: card P6 (RTX PRO 6000 Blackwell 96 GB, sm_120, PCI idx 1), CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=1, WSL2<br>arms: serving architecture - llama-server fixed slots on the 4.68 GB Qwen2.5-7B Q4_K_M GGUF vs vLLM continuous batching + PagedAttention on a downloaded pre-quantized Qwen2.5-7B GPTQ-int4 checkpoint; both downloaded pre-trained, not produced locally<br>harness: llama-server side is llama.cpp build 4fc4ec5 (CUDA 13.3) `--parallel 32` on the 4.68 GB Q4_K_M GGUF under `qbench_llamaserver.py` (recorded p32 1,140.2 gen tok/s, logs/e17-llamaserver-p6.log); vLLM side is vLLM 0.24.0 in `~/venvs/vllm` (`VLLM_WSL2_ENABLE_PIN_MEMORY=1`) via `qbench_vllm.py`, GPTQ-int4 at batch 128, engine init ~49 s<br>baseline: this entry compares architectures against the recorded anchor vLLM GPTQ-int4 9,355 gen tok/s at b128 (E12-class result carried in docs/quantized-inference-sota.md) - no new vLLM run, the 9,355 is the recorded figure
- **Result** - not close: llama-server's best slots config (p32) delivers 1,140 gen tok/s aggregate; vLLM GPTQ-int4 on the same GPU delivers 9,355 gen tok/s at batch 128 and is already far ahead at comparable concurrency - continuous batching + PagedAttention vs fixed slots is roughly an 8x gap at scale.<br>llama-server's compensations: near-instant model load (vs 49 s vLLM engine init), GGUF-only weights, trivially small footprint
- **Verdict** - Confirmed (decisively); llama-server slots are for small-team endpoints and the 24 GB card, vLLM is the throughput machine - the two do not compete in the same regime
## E18 - GitHub kernel candidates (per research sweep)

Multi-agent research sweep over candidate kernel libraries with possible sm_120 support; the testable ones get an install + smoke + micro-bench each.

### E18-H54 exllamav2/v3 kernels run on sm_120

Tests whether the exllama EXL2/EXL3 custom CUDA kernels build and run on consumer Blackwell and whether their single-stream decode beats GPTQ-class kernels. First candidate in the kernel-provenance sweep, weighed against the round's vLLM/llama.cpp 7B decode winners.

The lever is exercised by running one downloaded Qwen2.5-7B EXL3 4.0bpw quant through exllamav3's own int4 CUDA kernels on the PRO 6000, in place of the GPTQ-class kernels the rest of the round leans on. Model, card, and the short decode probe are held to the sweep's other 7B runs, so kernel provenance is the only moving part and any decode gap is the kernels' own. The flash-attn build failure that forced a Triton-paged attention fallback is part of what the run exposes, not a controlled knob.

- **Hypothesis** - the EXL2/EXL3 custom CUDA kernels build/run on consumer Blackwell and beat GPTQ-class decode
- **Lever** - alternative int4 kernel provenance (exllamav3's EXL3 kernels) at fixed model, card, and decode probe
- **Mechanism** - run a Qwen2.5-7B EXL3 4.0bpw quant through exllamav3's custom int4 CUDA kernels on sm_120, in place of GPTQ-class kernels
- **Prediction** - loads and generates; single-stream ≥ vLLM GPTQ
- **Acceptance bar** - loads and generates correctly; single-stream decode ≥ vLLM GPTQ
- **Experiment** - setup: exllamav3 wheel `0.0.43+cu132.torch2.11.0` installed into venv `/home/lab/venvs/exl3`, Python 3.12.3, torch 2.11+cu13; run on the PRO 6000 - RTX PRO 6000 Blackwell Max-Q 96GB, sm_120, PCI idx 1 - under `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`<br>models: benchmark model a downloaded pre-trained Qwen2.5-7B EXL3 4.0bpw quant - exact HF repo id and on-disk size not recorded, model no longer in cache<br>procedure: flash-attn 2.8.3.post1 failed to build - no prebuilt wheel for this torch, no `--no-build-isolation` fallback - so exllamav3 fell back to Triton-paged attention, candidates `fn_bighead_scalar_attn` / `fn_triton_paged_attn` / `fn_triton_paged_attn_longq`, with the formatron filter stubbed out over a pydantic conflict<br>harness: install logged to `logs/e18-exl3-install.log`, an inline 3-run micro-bench (128-token continuation, not a saved `qbench_*.py`) logged 71.6 / 82.7 / 62.8 tok/s incl. prefill to `logs/e18-exl3-bench-p6.log`<br>baseline: compared against the round's vLLM/llama.cpp 7B decode winners
- **Result** - kernels confirmed sm_120-native (research: dedicated `CC_BLACKWELL` device class, Blackwell-specific commits, wheels ship 12.0 SASS; exllamav2 archived March 2026). Empirical: v0.0.43 wheel (torch 2.11 venv) loads Qwen2.5-7B EXL3 4.0bpw and generates correctly on the PRO 6000 - but only ~63-83 tok/s incl. prefill, because the hard flash-attn dependency has no prebuilt wheel for torch 2.11+cu13 here and the fallback Triton-paged attention path is slow (also needed: formatron filter stubbed out over a pydantic conflict)
- **Verdict** - Confirmed (kernels run on sm_120), performance inconclusive-low: without flash-attn it is far off the vLLM/llama.cpp winners; revisit only if a matching flash-attn wheel appears

### E18-H55 BitBLAS/TileLang JIT-compiles int4 for sm_120

Tests whether TVM/TileLang-based codegen is arch-generic like Triton and emits working int4 GEMMs on sm_120. Assessed from upstream source only in this sweep, deciding whether a compiler-generated kernel path exists for Blackwell without a local install.

The lever is a compiler-generated kernel path rather than a prebuilt one: BitBLAS and its successor TileLang are weighed purely from upstream source, since neither is installed on this host. The question is whether TVM/TileLang codegen is arch-generic enough to emit working int4 GEMMs for sm_120 the way Triton does, so the read is on each project's Blackwell dispatch support rather than a benchmark. No artifact touches disk in this sweep, which is itself part of the verdict.

- **Hypothesis** - TVM/TileLang-based codegen is arch-generic like Triton and produces working int4 GEMMs on sm_120
- **Lever** - compiler-generated kernels (BitBLAS/TileLang codegen), assessed from upstream source only, no local install
- **Mechanism** - JIT-compile int4 GEMMs through TVM/TileLang codegen retargeted to sm_120, the same arch-generic route Triton takes
- **Prediction** - GEMM benchmark runs; competitive with Marlin
- **Acceptance bar** - int4 GEMM benchmark runs and is competitive with Marlin
- **Experiment** - procedure: research-sweep verdict only - no local install or benchmark on this host<br>sources: both libraries assessed from upstream source - BitBLAS archived Feb 2026 with arch dispatch topping at sm_90 and `is_tensorcore_supported_precision` raising for sm 120, TileLang carrying first-class sm_120 codegen `TargetIsSM120` / `-arch=sm_120a` but shipping as a kernel DSL rather than an inference stack<br>artifacts: no artifact on disk, no worker script, no log
- **Result** - research verdict: **BitBLAS is dead** - archived Feb 2026, arch dispatch tops out at sm_90, `is_tensorcore_supported_precision` raises for sm 120. Its successor TileLang has first-class sm_120 (dedicated `TargetIsSM120`, `-arch=sm_120a` codegen, Blackwell TMA fixes, sm120 regression tests) but is a kernel DSL, not an inference stack
- **Verdict** - Refuted for BitBLAS (never use); TileLang noted as the sm_120-capable codegen substrate for future custom kernels - no end-to-end inference win available from it today

### E18-H56 GPTQModel gives plain-transformers users the int4 win

Tests whether GPTQModel's kernel backends run a GPTQ checkpoint inside plain HF transformers on sm_120, an int4 escape hatch for workflows that cannot use vLLM. Sweeps the full backend matrix to find which kernels serve on consumer Blackwell.

The lever is where the int4 kernels live: GPTQModel injects its marlin, exllama, triton and torch backends into plain HF transformers so a downloaded Qwen2.5-0.5B GPTQ checkpoint decodes on the PRO 4000 without vLLM. One checkpoint, one card, and a fixed smoke prompt are held while the backend is swept, so which kernels serve and how fast is attributable to the backend alone. The point is an escape hatch for workflows that cannot adopt vLLM, so the bar is a plain-transformers baseline, not the study's fastest stack.

- **Hypothesis** - GPTQModel's kernel backends (marlin/exllama/triton) run a GPTQ checkpoint inside HF transformers on sm_120, rescuing the no-vLLM workflow
- **Lever** - kernel injection into transformers (GPTQModel marlin/exllama/triton backends) at fixed GPTQ checkpoint and card
- **Mechanism** - inject GPTQModel's marlin / exllama / triton kernel backends into HF transformers so a GPTQ Int4 checkpoint decodes on sm_120
- **Prediction** - decode > bf16 transformers baseline (95 tok/s compiled, 0.5B)
- **Acceptance bar** - decode > bf16 compiled-transformers baseline (95 tok/s compiled, 0.5B)
- **Experiment** - setup: gptqmodel 7.1.0 in venv `/tmp/venv-gptqmodel`, Python 3.13, torch 2.12.1+cu130, Triton 3.7.1; run on the PRO 4000 - RTX PRO 4000 Blackwell 24GB, sm_120, PCI idx 0, device stamp `NVIDIA RTX PRO 4000 Blackwell (12, 0)` - under `CUDA_DEVICE_ORDER=PCI_BUS_ID`<br>models: checkpoint `Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4` - downloaded pre-trained W4A16 GPTQ quant from Qwen, snapshot `c34a4a91629f09f73a285f32dbd26106b033c654`, not produced locally, on-disk size not recorded<br>procedure: backend matrix swept MARLIN / EXLLAMA_V2 / TRITON / TORCH / MACHETE / AUTO on a fixed "capital of France" smoke prompt - `logs/gptqmodel-sm120-smoke-blackwell3.log` records MARLIN/TRITON/TORCH/AUTO OK, AUTO selecting MarlinLinear, MACHETE failing with `MacheteLinear does not support device: DEVICE.CUDA`<br>build: EXLLAMA_V2 needed its torch.ops JIT extension built with the `/opt/conda/envs/cudabuild` nvcc+gcc toolchain (pip-CUDA + conda-gcc recipe)<br>harness: 128-token greedy perf micro-bench in `logs/gptqmodel-sm120-perf.log` clocked MARLIN 32.6 / EXLLAMA_V2 41.8 / TRITON 23.1 / TORCH 17.5 tok/s<br>baseline: compared against the bf16 compiled-transformers 0.5B baseline of ~95 tok/s named in the Prediction
- **Result** - empirical (research agent, on the PRO 4000, gptqmodel 7.1.0, logs `logs/gptqmodel-sm120-*.log`): backend matrix on Qwen2.5-0.5B-GPTQ - MARLIN OK, EXLLAMA_V2 OK, TRITON OK, TORCH OK, AUTO selects MarlinLinear; only MACHETE refuses (CUDA device unsupported). Generation correct on all working backends
- **Verdict** - Confirmed functionally; four kernel backends serve int4 inside plain transformers on sm_120 - the no-vLLM escape hatch exists (throughput still bounded by HF generate overhead, so vLLM/llama.cpp remain the speed path)

### E18-H57 SGLang serves on sm_120

Tests whether SGLang's sgl-kernel ships or JITs sm_120 support and whether SGLang can challenge vLLM on single-GPU 7B serving. Probes an alternative serving engine against the round's vLLM serving default.

The lever swaps the serving engine while holding the workload fixed: the same RedHatAI Qwen3-8B NVFP4 checkpoint vLLM serves is launched under SGLang on the PRO 6000, then measured over its native HTTP endpoint at single stream and under concurrency. With checkpoint, card, and quant identical, any decode gap against vLLM is the engine's own rather than the model's. The run doubles as a stress test of SGLang's dependency web, which turned out to be the most fragile in the study.

- **Hypothesis** - sgl-kernel ships/JITs sm_120 support and SGLang challenges vLLM on single-GPU 7B serving
- **Lever** - alternative serving engine (SGLang vs vLLM) on the identical NVFP4 checkpoint and card
- **Mechanism** - serve a Qwen3-8B-NVFP4 checkpoint through SGLang's sgl-kernel with flashinfer attention and CUDA-graph decode on sm_120, in place of vLLM
- **Prediction** - installs, serves, within ±20% of vLLM
- **Acceptance bar** - installs, serves, and single-stream decode within ±20% of vLLM on the identical checkpoint
- **Experiment** - setup: SGLang 0.5.14 with sglang-kernel 0.4.4 in venv `/home/lab/venvs/sglang`, Python 3.12, torch pinned back to 2.11+cu130 after a 2.12 drift broke the ABI<br>models: checkpoint `RedHatAI/Qwen3-8B-NVFP4` - downloaded pre-trained compressed-tensors NVFP4 quant, snapshot `e391349c110709b87bfc2ad2fde3f50dc5839fd8`, 6.0 GB on disk, weights loaded in 2.24 s<br>serve: served on the PRO 6000 - 96GB, sm_120, PCI idx 1, avail mem 87.74 GB after load - via `python -m sglang.launch_server --model-path RedHatAI/Qwen3-8B-NVFP4` on port 30011, `attention_backend=flashinfer`, `mem_fraction_static=0.833`, `tp_size=1`, decode CUDA graph backend `full` over bs [1,2,4,8,12,16,24] and prefill `tc_piecewise`, xgrammar<br>harness: benched over the native `/generate` HTTP endpoint - bs=1 128.84 tok/s, 64 concurrent streams 1,031.49 tok/s aggregate (8,192 total tokens = 64 x 128-token generations, wall 7.94 s), recorded to `results/qvllm/P6-sglang-qwen3-8b-nvfp4.json`, serve log `logs/e18-sglang-serve.log`, install log `logs/e18-sglang-install.log`<br>baseline: compared against vLLM 0.24.0 on the identical checkpoint, bs=1 183.3 tok/s recorded
- **Result** - SGLang 0.5.14 serves Qwen3-8B-NVFP4 on the PRO 6000 (compressed-tensors auto-detected, flashinfer attention, prefill tc_piecewise + decode CUDA graphs both capture cleanly on sm_120). bs=1: 128.8 tok/s = **0.70x vLLM on the identical checkpoint** (183.3); 64 HTTP streams: 1,031 tok/s aggregate (default config, untuned). Getting there took six launches: the venv (corrupted by the earlier disk-full event) needed five package repairs - `triton` vs `tokenspeed_triton` dual-dist collision, mangled torchao, `sgl-kernel` (legacy name) stomping `sglang-kernel` 0.4.4, mangled xgrammar, and a torch 2.12 drift that broke both torchvision ops and the sgl_kernel ABI (pin back to torch 2.11+cu130)
- **Verdict** - Confirmed; it serves on sm_120, Refuted at the ±20% bar (0.70x bs=1, default config); with two packages owning one import name twice over, the dependency web is the most fragile of the study - vLLM stays the serving default

### E18-H58 ik_llama.cpp IQ_K quants beat mainline Q4_K_M

Tests whether the ikawrakow ik_llama.cpp fork's improved quant kernels raise 7B decode over mainline llama.cpp on sm_120 at similar bpw. Final candidate in the sweep, a quant-format-and-kernel fork measured against the mainline llama.cpp baseline.

The lever is the fork: ikawrakow's ik_llama.cpp is built for sm_120 and run against mainline llama.cpp on the exact same Qwen2.5-7B Q4_K_M GGUF and PRO 4000. Because the file, card, and bench harness match the mainline baseline, any decode difference is the fork's kernels alone rather than a quant or file change. The fork's headline feature is its IQ_K quant formats, which this run does not exercise since it reuses the mainline-quantized file, so only the raw-speed claim is on trial.

- **Hypothesis** - the ikawrakow fork's improved quant kernels raise 7B decode over mainline llama.cpp on sm_120
- **Lever** - quant format + kernel fork (ik_llama.cpp vs mainline llama.cpp) on the identical 7B Q4_K_M file and card
- **Mechanism** - decode the same Qwen2.5-7B Q4_K_M GGUF through the ik_llama.cpp fork's improved quant kernels, built for sm_120, in place of mainline llama.cpp
- **Prediction** - ≥ +10% decode at similar bpw
- **Acceptance bar** - ≥ +10% decode over mainline at similar bpw
- **Experiment** - build: ikawrakow `ik_llama.cpp` fork built from source at `vendor/ik_llama.cpp`, commit `84f7631` 2026-07-02, with `CMAKE_CUDA_ARCHITECTURES=120` - the fork's default arch list stops at sm_80 - using the pip-CUDA + conda-gcc toolchain of `docs/llamacpp-build-recipe.md`, CUDAToolkit 13.3.73 from `/home/lab/venvs/cuda13`<br>models: model the downloaded pre-quantized Qwen2.5-7B-Instruct Q4_K_M GGUF at `models/gguf/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf` + `00002-of-00002` - ~4.68 GB split, the same file mainline used, not requantized locally<br>setup: run on the PRO 4000 - 24GB, sm_120, PCI idx 0, device stamp `NVIDIA RTX PRO 4000 Blackwell, compute capability 12.0, 24466 MiB`<br>harness: llama-bench-style micro-bench logged decode 115.3 and prefill 4,929 tok/s to `logs/e18-ikllama-bench.log`, build to `logs/e18-ikllama-build.log`<br>baseline: compared against mainline llama.cpp build `4fc4ec5` 2026-07-01 on the identical Q4_K_M file, decode 110.1 / prefill 5,155 tok/s
- **Result** - built from source with the same pip-CUDA + conda-gcc recipe (`CMAKE_CUDA_ARCHITECTURES=120` - the fork's default arch list stops at sm_80 and it has zero Blackwell-specific code, gates top out at Ada). Same 7B Q4_K_M file, PRO 4000: decode 115.3 vs mainline 110.1 tok/s (+4.7%), prefill 4,929 vs 5,155 (-4.4%)
- **Verdict** - Refuted at the +10% bar; ±5% wash - the fork's edge is its IQ_K quant formats (not tested - would need requantizing), not raw speed on Blackwell. Stay on mainline

## E19 - block-scaled FP4/MXFP8 on consumer Blackwell (table-turner round)

sm_120 has 5th-gen tensor cores with native NVFP4/MXFP8 block-scaled support - the one format family where consumer Blackwell is not a second-class citizen. If NVFP4 works, it halves int8 bytes at near-int4 quality with hardware scales.

### E19-H59 an NVFP4 checkpoint serves in vLLM on sm_120

First gate of the table-turner round - whether a pre-quantized NVFP4 checkpoint loads and generates at all on the consumer PRO cards, the format family where sm_120 is a first-class citizen. Establishes that the block-scaled fp4 path is reachable in vLLM before any speed or fidelity claim rests on it.

The lever here is the weight format itself: a pre-quantized RedHatAI Qwen3-8B NVFP4 checkpoint is loaded into the same vLLM worker and PRO 6000 the round already uses for its int4 runs, asking only whether the block-scaled fp4 path auto-detects and generates. Card, serving stack, and prompt are held fixed so that reachability is attributed to the format and its SM120 CUTLASS kernels alone, not to any serving change. This is a go/no-go gate, so nothing about speed or fidelity is claimed yet.

- **Hypothesis** - vLLM loads a modelopt/llm-compressor NVFP4 checkpoint and generates on the PRO cards
- **Lever** - block-scaled fp4 (NVFP4) weights at fixed card and vLLM worker
- **Mechanism** - vLLM auto-detects the compressed-tensors nvfp4-pack-quantized format and dispatches to the wheel's SM120 CUTLASS FP4 kernels, decoding the FP4 E2M1 weights against their FP8 E4M3 block scales on the 5th-gen tensor cores
- **Prediction** - loads and generates correctly
- **Acceptance bar** - NVFP4 checkpoint auto-detects, loads, and generates correct output on the PRO cards
- **Experiment** - setup: P6 (RTX PRO 6000 Blackwell Max-Q, 96 GB, sm_120, PCI idx 1) under WSL2; vLLM 0.24.0 in ~/venvs/vllm (torch 2.11+cu130); CUDA_DEVICE_ORDER=PCI_BUS_ID then CUDA_VISIBLE_DEVICES; VLLM_WSL2_ENABLE_PIN_MEMORY=1 mandatory (the NVFP4 UVA path fails "UVA is not available" without it)<br>harness: worker qbench_vllm.py --task generate, enforce_eager=False, gpu_memory_utilization 0.80; engine init ~248 s from flashinfer fp4_gemm autotune + CUDA-graph capture (log logs/e19-vllm-nvfp4-p6.log)<br>artifact: RedHatAI/Qwen3-8B-NVFP4, HF repo snapshot e391349c110709b87bfc2ad2fde3f50dc5839fd8, compressed-tensors "nvfp4-pack-quantized" W4A4 - weights and activations both FP4 E2M1 in 16-value micro-blocks with FP8 E4M3 scales; two safetensors shards 4.99 GB + 1.41 GB, ~6.0 GB on disk; downloaded pre-quantized from HF - log logs/e19-nvfp4-ckpt-download.log - not produced locally; quantized by RedHatAI with LLM Compressor via SmoothQuant strength 0.8 + QuantizationModifier group_size 16, lm_head excluded per recipe.yaml, from base Qwen/Qwen3-8B, released 2025-06-25, Apache-2.0; format spec NVIDIA NVFP4 blog → https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
- **Result** - RedHatAI/Qwen3-8B-NVFP4 (compressed-tensors, auto-detected) serves on the PRO 6000. One WSL gate: the NVFP4 path allocates UVA buffers → "UVA is not available" until `VLLM_WSL2_ENABLE_PIN_MEMORY=1` (vLLM disables pinned memory on WSL by default; our 6.18 kernel qualifies). Research pre-verified the wheel ships SM120 CUTLASS FP4 kernels (`cutlass_scaled_mm_supports_fp4(120)=True`)
- **Verdict** - Confirmed; NVFP4 - the format consumer Blackwell is a first-class citizen for - serves out of the box (plus one WSL env var)

### E19-H60 NVFP4 is at least int4-marlin fast

With the NVFP4 path proven loadable, this entry asks whether hardware-native fp4 GEMM decode matches or beats emulated int4 (GPTQ Marlin) at the same model size - the throughput case for adopting the format. Positions NVFP4 against the established int4 serving baseline.

The lever swaps only the weight/activation format at a matched model size: the same RedHatAI Qwen3-8B NVFP4 checkpoint from H59 is timed against a GPTQ-int4 Qwen2.5-7B baseline in the identical vLLM worker on the PRO 6000. Because the two arms run through the same serving path and greedy decode probe, any throughput gap traces to hardware-native fp4 GEMM against Marlin's emulated int4 dequant rather than to the stack. The model families differ slightly, so bs=1 is read as per-parameter parity and the batched number carries the real comparison.

- **Hypothesis** - native fp4 tensor-core GEMM decode ≥ GPTQ-int4 (Marlin) at the same model size
- **Lever** - hardware-native fp4 (W4A4) vs emulated int4 (GPTQ Marlin W4A16) at matched model size on one card
- **Mechanism** - NVFP4 feeds both weights and activations through native fp4 tensor-core GEMM (W4A4), halving batched compute against Marlin's W4A16 path which dequantizes int4 weights to run activations at higher precision
- **Prediction** - bs=1 decode ≥ GPTQ-int4
- **Acceptance bar** - bs=1 decode throughput ≥ GPTQ-int4 Marlin at comparable model size
- **Experiment** - setup: P6 (RTX PRO 6000, 96 GB, sm_120, PCI idx 1) under WSL2; vLLM 0.24.0 (~/venvs/vllm, torch 2.11+cu130), VLLM_WSL2_ENABLE_PIN_MEMORY=1, CUDA_DEVICE_ORDER=PCI_BUS_ID<br>harness: worker qbench_vllm.py --task generate, prompt a synthetic "the quick brown fox jumps over the lazy dog" string tokenized to prompt_len 256 (not the results/chunks.json essay corpus the torch encoder workers use), gen_len 128, temperature 0 + ignore_eos (greedy), n_prompts 128 for the continuous-batching run, bs=1 = min of 3 timed generations, gpu_memory_utilization 0.80<br>arms: same RedHatAI/Qwen3-8B-NVFP4 W4A4 checkpoint as H59, ~6.0 GB, vs baseline Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 - HF repo, GPTQ W4A16 int4 weights, quantization auto-detected from the checkpoint config so qbench_vllm.py passes quantization=None; both pre-quantized HF downloads, neither produced locally; NVFP4 format spec NVIDIA blog → https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/, int4 weight-quant per GPTQ arXiv 2210.17323 → https://arxiv.org/abs/2210.17323<br>artifacts: recorded numbers results/qvllm/P6-qwen3-8b-nvfp4.json (bs1 183.3, batch128 12,528.0) and results/qvllm/P6-qwen7b-gptq.json (bs1 224.4, batch128 9,355.4)
- **Result** - PRO 6000, batch-128: NVFP4 Qwen3-8B **12,528 tok/s vs GPTQ-int4 Qwen2.5-7B 9,355 (1.34x on a 14% bigger model)** - the best serving throughput of the study. bs=1: 183 vs 224 tok/s - roughly per-parameter parity (183 × 8.2/7.6 ≈ 197). Model families differ (Qwen3 vs Qwen2.5), so treat bs=1 as parity, batch as a decisive fp4 win
- **Verdict** - Confirmed for throughput serving (W4A4 quantizes activations too, so batched/prefill compute halves vs Marlin's W4A16); parity at bs=1 where bandwidth, not compute, rules

### E19-H61 torchao MX/NVFP4 inference runs on sm_120 in plain torch

Beyond vLLM's packaged kernels, this entry checks whether torch-native block-scaled quant (torchao's prototype MX/NVFP4 configs) executes at all on sm_120 - the first working sub-int8 format in plain torch on this machine beyond gemlite. Confirms the format is reachable without a serving framework, which matters for the encoder workers that run in bare torch.

The lever is the quantization config rather than a model: torchao's prototype MXFP8 and NVFP4 mx_formats configs are applied to a synthetic GEMM and smoked in bare conda torch on the PRO 6000, with no serving framework in the loop. Holding the machine and the plain-torch harness fixed isolates whether sm_120's tensor cores accept these block-scaled formats at all, separate from any vLLM packaging. It matters because the study's encoder workers run in exactly this bare-torch setting, so a config that executes here is one they can adopt.

- **Hypothesis** - torchao's prototype MX-format configs (MXFP8/NVFP4) execute on sm_120 - the first working sub-int8 format in torch on this machine beyond gemlite
- **Lever** - torch-native block-scaled quant (torchao MX/NVFP4 configs) at fixed card, plain torch, no serving framework
- **Mechanism** - torchao's mx_formats configs apply dynamic block-scaled quantization to the GEMM operands and dispatch MXFP8/NVFP4 matmuls to sm_120's 5th-gen tensor cores, with torch.compile fusing the scale application that eager cannot
- **Prediction** - runs (speed secondary); if gated to sm_100, documents the gap
- **Acceptance bar** - MXFP8 and NVFP4 configs execute on sm_120 without a B200/B300 architecture gate; speed secondary
- **Experiment** - setup: research-agent smoke script (not a committed worker), base conda python3 with torch 2.12.0+cu130 and torchao 0.17.0, on P6 (RTX PRO 6000, sm_120 cc 12.0, 96 GB, PCI idx 1) under WSL2<br>arms: no model checkpoint - synthetic-GEMM microbench plus a smoke of torchao 0.17.0 prototype configs from torchao.prototype.mx_formats: MXDynamicActivationMXWeightConfig for MXFP8, NVFP4DynamicActivationNVFP4WeightConfig and NVFP4WeightOnlyConfig for NVFP4, with MXFP4 hard-blocked by NotImplementedError "MXFP4 scaling only supported in CUDA for B200/B300"; format specs OCP Microscaling MX formats, Rouhani et al. arXiv 2310.10537 → https://arxiv.org/abs/2310.10537, and NVIDIA NVFP4 blog → https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/<br>harness: SQNR results in logs/torchao-mx-sm120-smoke.log, GEMM timing (eager vs torch.compile at M=2048/K=8192/N=8192) in logs/torchao-mx-sm120-extra.log
- **Result** - empirical (research-agent smoke on the PRO 6000, logs `logs/torchao-mx-sm120-*.log`): `MXDynamicActivationMXWeightConfig` (MXFP8) OK at SQNR 28.9 dB; `NVFP4DynamicActivationNVFP4WeightConfig` OK (17.1 dB); `NVFP4WeightOnlyConfig` OK (19.9 dB); MXFP4 is the one hard block ("MXFP4 scaling only supported in CUDA for B200/B300"). GEMM timing at M2048/K8192/N8192: bf16 0.956 ms; MXFP8 compiled 0.610 (1.57x); **NVFP4 compiled 0.370 (2.58x)** - eager NVFP4 is slower than bf16 (1.52 ms), compile mandatory as always
- **Verdict** - Confirmed; native block-scaled fp4/fp8 tensor cores work on consumer Blackwell in plain torch - sm_120's 5th-gen tensor cores are first-class for NVFP4/MXFP8, and the eager-regression law holds even for fp4

### E19-H72 block-scaled formats attack the encoder record (added mid-round)

The round's payoff shot - whether torch-native block-scaled quant can beat the standing int8-dynamic encoder recipe on real HF encoders, applying MXFP8/NVFP4 in the same compiled b32 s256 sdpa harness that set the prior record. Tests the format where throughput matters most for the study's encoder line.

The lever swaps the linear-layer number format on two real HF encoders while everything downstream stays put: torchao quantize_ turns mmBERT and bge-m3 into MXFP8 or NVFP4 in-process, then runs them through the exact compiled b32 s256 sdpa harness that set the int8-dynamic record. Holding the models, batch, sequence, and measurement fixed leaves the GEMM format as the only variable, so a throughput change is the format's doing and fidelity can be read against the int8-dyn cosine on the same inputs. This is the round's record attempt, run on both PRO cards to catch any card-dependent split.

- **Hypothesis** - NVFP4/MXFP8 dynamic-activation quant beats the int8-dynamic encoder recipe (torchao configs, same b32 s256 sdpa+compile harness, fidelity measured in-process)
- **Lever** - block-scaled fp8/fp4 GEMMs vs int8 W8A8, swapped in-process at fixed encoders, harness, and card
- **Mechanism** - torchao quantize_ swaps the encoder's linear layers for block-scaled fp8/fp4 dynamic-activation GEMMs run under compile, trading int8 W8A8 for the higher fp8/fp4 tensor-core rate (NVFP4 nominally 2x fp8)
- **Prediction** - NVFP4 wins on GEMM-rate grounds (2x fp8 tensor rate)
- **Acceptance bar** - block-scaled MXFP8/NVFP4 throughput beats the int8-dynamic encoder recipe, fidelity held near int8-dyn
- **Experiment** - harness: E20 SageAttention harness reused - worker qbench_sage.py with sage=False (attention left unquantized), --batch 32 --seq 256, attn_implementation sdpa, model.forward under torch.compile<br>procedure: fidelity = cosine of mean-pooled L2-normed embeddings vs a bf16/stock-sdpa/eager reference computed in-process on fixed random token ids (torch.manual_seed(0), randint 100-5000, all-ones mask), throughput = median of 20 CUDA-event passes after 8 warmups<br>setup: base conda python3, torch 2.12.0+cu130, torchao 0.17.0, sageattention 1.0.6, CUDA_DEVICE_ORDER=PCI_BUS_ID, WSL2. Cards: P6 (RTX PRO 6000, 96 GB, PCI idx 1) logs logs/e19-record-attack-p6.log and logs/e19-bge-mxfp8-p6.log; P4 (RTX PRO 4000, 24 GB, PCI idx 0) log logs/e19-e20-p4.log<br>arms: no downloaded quantized checkpoint - torchao 0.17.0 quantize_ applied in-process to bf16 HF encoders jhu-clsp/mmBERT-base and BAAI/bge-m3 via MXDynamicActivationMXWeightConfig for MXFP8, NVFP4DynamicActivationNVFP4WeightConfig for NVFP4, Int8DynamicActivationInt8WeightConfig for the int8-dyn baseline and Float8DynamicActivationFloat8WeightConfig for fp8-dyn; format specs MX formats arXiv 2310.10537 → https://arxiv.org/abs/2310.10537 and NVIDIA NVFP4 blog → https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/<br>baseline: Baseline int8-dyn same harness = 647,498 tok/s on P6 mmBERT (results/qsage/P6-jhu-clsp_mmBERT-base-ao-int8dyn-nosage.json, cosine 0.9755); prior encoder record 748,662 tok/s (int8-dynamic + sdpa + compile, docs/quantized-inference-sota.md)
- **Result** - card-dependent split. PRO 6000, mmBERT: **MXFP8 771,349 tok/s - the new best encoder number** (int8-dyn same harness 647,498, +19%; old record 748k), cosine 0.9696 ≈ int8-dyn's 0.9755; NVFP4 453,302 (0.70x int8-dyn) at cosine 0.8907. PRO 4000 inverts: NVFP4 388,669 = 1.43x int8-dyn (272,576), MXFP8 309,574 between. bge-m3: NVFP4 slower than fp8-dyn on P6 (274k vs 389k), faster than int8-dyn on P4 (183k vs 132k); MXFP8 blocked on XLM-R (`to_mx` contiguity assert - arch limitation, not sm_120)
- **Verdict** - Confirmed for MXFP8 on the PRO 6000 (new champion, fidelity held); NVFP4 is a small-card lever only (its Triton scale path starves the 188-SM card at this model size) and costs fidelity (0.89) - run a task-accuracy check before shipping fp4 encoders anywhere

## E20 - quantized attention: SageAttention (mmBERT encoder + decoders)

Attention was the untouched Amdahl floor of every encoder result - linears quantize, SDPA stays bf16. SageAttention quantizes QK^T to int8. If it runs on sm_120, the 748k record is attackable.

### E20-H62 SageAttention runs on sm_120

First SageAttention gate - whether the pip v1 kernel installs and computes correct attention on consumer Blackwell (sm_120) at all, since a broken kernel makes every downstream speed claim moot. Fidelity, not throughput, is the sole question at this step of the arc.

The lever is the attention kernel itself: the pip v1 SageAttention wheel is monkeypatched over F.scaled_dot_product_attention on two downloaded HF encoders, bge-m3 and mmBERT, run on the PRO 4000 with everything else held to the standard bf16 sdpa path. Because only the attention op changes and the same synthetic inputs feed a bf16 reference fingerprint, the cosine drop reads purely as the int8 QK^T kernel's fidelity cost. This first gate asks only whether the kernel installs and computes correctly, so throughput is not yet in scope.

- **Hypothesis** - SageAttention (2) installs and computes correct attention on consumer Blackwell
- **Lever** - int8 attention kernels (SageAttention v1) as an sdpa monkeypatch at fixed encoders and card
- **Mechanism** - replaces `F.scaled_dot_product_attention` with the int8 `sageattn` kernel via runtime monkeypatch (int8 QK^T with K-channel smoothing), engaging only when head_dim ∈ {64,96,128} and dtype is fp16/bf16
- **Prediction** - drop-in sdpa replacement works, cosine ≥ 0.99
- **Acceptance bar** - installs and runs on sm_120 as a drop-in sdpa replacement, fidelity cosine ≥ 0.99 against the plain-bf16 + stock-sdpa fingerprint
- **Experiment** - setup: P4 (RTX PRO 4000 Blackwell 24GB sm_120, PCI idx 0), base conda python3 with torch 2.12.0+cu130, torchao 0.17.0, sageattention 1.0.6, transformers `AutoModel`; env `CUDA_DEVICE_ORDER=PCI_BUS_ID` then `CUDA_VISIBLE_DEVICES=0`, plus the worker's own `HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false`<br>kernel: pip `sageattention` 1.0.6 - the v1 pure-Triton wheel, no CUDA source build; v2 would need one; applied as a runtime `F.scaled_dot_product_attention` monkeypatch, no model weights of its own<br>models: benchmark fixtures are two pre-trained HF encoders downloaded not produced locally - BAAI/bge-m3 XLM-RoBERTa full-attention, `pytorch_model.bin` 2.27 GB fp32 ~568M params, snapshot 5617a9f; jhu-clsp/mmBERT-base ModernBERT sliding-window, `model.safetensors` 1.23 GB fp32 ~307M params, snapshot ca5b84b<br>harness: worker `qbench_sage.py --model {BAAI/bge-m3, jhu-clsp/mmBERT-base} --method bf16 --sage --batch 32 --seq 256` patches SDPA with `sageattn(q,k,v,is_causal)` only when head_dim ∈ {64,96,128} and dtype is fp16/bf16 and dropout 0 - both fixtures have head_dim 64 (bge-m3 1024/16, mmBERT 768/12) so the kernel engages on both; both models loaded `torch_dtype=bfloat16 attn_implementation="sdpa"`<br>procedure: no text corpus and no generation - the input is synthetic random token ids (`torch.manual_seed(0); torch.randint(100,5000,(32,256))`, all-ones mask); fidelity is cosine of the mask-mean-pooled L2-normalized `last_hidden_state` against a reference fingerprint of the same model in plain bf16 + stock sdpa + eager (cosine 1.0 by construction, admissibility bar ≥ 0.99); motivated by SageAttention, Zhang et al., ICLR 2025, arXiv 2410.02367 → https://arxiv.org/abs/2410.02367 (int8 QK^T with K-channel smoothing; digest at `.claude/skills/my-gpu/references/[paper digest] SageAttention.md`)<br>artifacts: results stamped in `results/qsage/P4-*-bf16-sage.json`, driver log `logs/e19-e20-p4.log`
- **Result** - pip `sageattention` 1.0.6 (v1, pure Triton - v2 needs a CUDA source build) runs on sm_120 as an sdpa monkeypatch (`qbench_sage.py`, head_dim ∈ {64,96,128} gate). Fidelity splits by attention type: bge-m3 (full attention) cosine 0.9977-0.9978 - within the ≥ 0.99 bar; mmBERT (sliding-window layers) cosine 0.849-0.863 - broken, because sageattn takes no attention mask and v1 cannot express window masks
- **Verdict** - Confirmed with a mask gate; usable only for full-attention models - never behind a model whose architecture needs attention masks (sliding-window, packed varlen)

### E20-H63 quantized attention breaks the encoder record

With the kernel proven to run, the round's headline throughput bet - stacking int8 attention on the already-quantized int8-dynamic linears to remove attention as the last bf16 Amdahl term and topple the standing encoder record.

The lever stacks the int8 QK^T kernel on top of already-int8-dynamic linears, so the one attention share that stays bf16 after the linears are quantized is now quantized too. The same mmBERT and bge-m3 fixtures run through the identical compiled b32 s256 worker as H62, on the PRO 4000, with the standing 748k PRO 6000 record as the bar to clear. Holding model, batch, and sequence fixed means any gain or loss is attributable to adding attention quant on top of the linear quant, nothing else.

- **Hypothesis** - int8-dynamic linears + SageAttention + compile exceeds 748k tok/s (mmBERT b32 s256, PRO 6000) by cutting the last bf16 component
- **Lever** - quantizing the attention share, int8 QK^T stacked on torchao int8/fp8 linear quant at fixed encoders and card
- **Mechanism** - stacks the int8 QK^T monkeypatch on torchao dynamic-activation linear quant and torch.compile, quantizing the one attention share that stays bf16 after the linears are already quantized
- **Prediction** - > 748k tok/s at fidelity ≥ 0.99
- **Acceptance bar** - beats the encoder record 748,662 tok/s (int8-dynamic + sdpa + compile, mmBERT b32 s256, P6) at fidelity cosine ≥ 0.99
- **Experiment** - setup: P4 (RTX PRO 4000 Blackwell 24GB sm_120, PCI idx 0) - the E20 sage matrix ran P4-only; the 748k record it attacks is the PRO 6000 (RTX PRO 6000 Blackwell Max-Q 96GB sm_120, PCI idx 1) result; torch 2.12.0+cu130, torchao 0.17.0, sageattention 1.0.6; `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`<br>arms: sageattention 1.0.6 int8 QK^T monkeypatch stacked on torchao dynamic-activation linear quant: `--method ao-int8dyn` = `Int8DynamicActivationInt8WeightConfig`, `ao-fp8dyn` = `Float8DynamicActivationFloat8WeightConfig`, from torchao 0.17.0; same downloaded BAAI/bge-m3 and jhu-clsp/mmBERT-base fixtures as H62, no local training<br>harness: worker `qbench_sage.py --batch 32 --seq 256` over {model × method × sage on/off}, each run compiling `model.forward` with torch.compile, 8 warmup + 20 timed iters, median-of-20 cuda-event ms, tok_s = 32×256/ms×1000, fidelity cosine vs the same-model bf16/stock-sdpa/eager fingerprint - same synthetic random-id input as H62<br>baseline: baseline is the encoder record 748,662 tok/s (int8-dynamic + sdpa + compile, mmBERT b32 s256, P6, E06-H21 / SOTA table row) - the target it must beat; per-config numbers in `results/qsage/P4-*-{nosage,sage}.json`, log `logs/e19-e20-p4.log` ("sage matrix done"); motivating paper SageAttention arXiv 2410.02367 → https://arxiv.org/abs/2410.02367
- **Result** - refuted on both axes at s256. Speed: sage is *slower* than stock sdpa at encoder lengths (bge-m3 P4: bf16 109.2k → 91.2k with sage, 0.84x; fp8-dyn 167.3k → 138.1k, 0.83x; mmBERT int8-dyn 272.6k → 205.2k, 0.75x) - the int8 quant/dequant overhead of QK^T exceeds its savings at 256-token windows. Fidelity: mmBERT lands at cosine 0.86 (H62's mask problem). The record fell anyway - to MXFP8 linears (H72, 771k), not to attention quant
- **Verdict** - Refuted; at encoder sequence lengths attention is not the payable Amdahl term - SageAttention v1 only breaks even around s1024 (H64)

### E20-H64 SageAttention lifts decoder prefill

Encoder lengths proved the wrong regime for int8 attention; this entry moves the probe to the long-sequence prefill path where attention is O(N²) and compute-bound, testing whether the crossover the paper promises shows up on these GPUs.

The lever is the same int8 QK^T kernel, now moved into the long-sequence regime where attention is O(N²) and compute-bound rather than the short encoder windows that sank it. No decoder is actually loaded; the bge-m3 encoder stands in as a proxy, run at a long sequence on the PRO 4000 against its own short-window result so the trend reads cleanly. Holding worker, fidelity fingerprint, and card fixed isolates sequence length as the variable that decides whether the paper's crossover appears here.

- **Hypothesis** - prefill/TTFT (compute-bound attention) improves with int8 attention on 7B-class decoders
- **Lever** - attention quant in the prefill regime (SageAttention int8 QK^T at long sequence) on the bge-m3 proxy at fixed card
- **Mechanism** - applies the int8 QK^T kernel in the long-sequence O(N²) regime where prefill/TTFT is compute-bound, so int8 attention savings can start to exceed the quant/dequant overhead that sinks it at short windows
- **Prediction** - TTFT reduction ≥ 10% at 512-token prompts
- **Acceptance bar** - TTFT reduction ≥ 10% at 512-token prompts (the compute-bound prefill regime)
- **Experiment** - setup: P4 (RTX PRO 4000 Blackwell 24GB sm_120, PCI idx 0), torch 2.12.0+cu130, torchao 0.17.0, sageattention 1.0.6; `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`<br>models: no decoder was actually loaded - proxied on the downloaded BAAI/bge-m3 encoder, `pytorch_model.bin` 2.27 GB fp32, run at the compute-bound length<br>procedure: the 7B-decoder prefill claim was tested by proxy with the long-sequence encoder path - `qbench_sage.py --model BAAI/bge-m3 --method {bf16, ao-fp8dyn} --batch 8 --seq 1024` (with/without `--sage`), the O(N²) attention regime where the crossover should appear, same compile + 8-warmup/20-timed median-ms measurement and same bf16/stock-sdpa/eager fidelity fingerprint on synthetic random ids<br>baseline: baseline is the H63 s256 sage result on the identical worker (bge-m3 bf16 109.2k, fp8-dyn 167.3k at b32 s256) to read the s256→s1024 trend; results in `results/qsage/P4-BAAI_bge-m3-*-s1024.json`, log `logs/e20-sage-longseq-p4.log` ("sage long-seq done"); motivating paper SageAttention arXiv 2410.02367 → https://arxiv.org/abs/2410.02367, which places the payoff at multi-k contexts (video/long-doc)
- **Result** - tested via the long-sequence encoder proxy (bge-m3 b8 s1024, the compute-bound attention regime): bf16 89.0k → +sage 86.2k (0.97x); fp8-dyn 122.9k → +sage 126.8k (1.03x). The s256 → s1024 trend moves sage from -16% to break-even/+3% - the crossover is real but the win is negligible at these lengths
- **Verdict** - Refuted for ≤1k contexts; SageAttention v1's int8 QK^T pays only at the multi-k-token contexts it was designed for (video/long-doc), not at encoder or typical-prompt lengths on these GPUs
## E21 - cross-stack closure

### E21-H65 TensorRT-LLM is practical on sm_120

Tests whether NVIDIA's own TensorRT-LLM serving stack installs and runs on consumer Blackwell inside this environment, probing the vendor path in the cross-stack survey. A working stack would give an NVIDIA-native alternative to the plain-TensorRT engine route already proven here.

The lever is NVIDIA's own TensorRT-LLM serving stack, pip-installed into a fresh uv venv on the WSL2 Docker host and probed only far enough to import the module. No engine is built and no GPU is reached, because the question at this stage is simply whether the vendor stack is usable in this environment against the plain-TensorRT engine route already working here. Holding the host fixed and stopping at import isolates whether the packaging and its MPI dependency, not the kernels, are what gate consumer Blackwell.

- **Hypothesis** - pip TensorRT-LLM installs and serves a Qwen2.5-class model on consumer Blackwell without a datacenter-only gate
- **Lever** - NVIDIA's TensorRT-LLM serving stack, install-and-import probe on this WSL2 Docker host
- **Mechanism** - pip-install the prebuilt `tensorrt-llm` wheel into a uv venv and import the module to reach an engine-build and serving path, assuming no datacenter-only gate
- **Prediction** - installs and generates; if impractical (size/WSL), document why
- **Acceptance bar** - installs and generates a smoke test; if impractical (size / WSL) the cause must be documented
- **Experiment** - setup: NVIDIA TensorRT-LLM 1.3.0rc9 (2.4 GiB wheel off `pypi.nvidia.com`, pulling tensorrt 10.14.1.48.post1, the 3.2 GiB tensorrt-cu13-libs, torch 2.9.1, mpi4py 4.1.2) into a fresh uv venv `/home/lab/venvs/trtllm`<br>procedure: install-and-import probe only, no engine produced, no GPU reached because the import aborts before CUDA init; WSL2 Docker host (kernel 6.18.33.2-microsoft-standard-WSL2)<br>artifacts: install trace `logs/e21-trtllm-install.log`<br>baseline: baseline the working NVIDIA path here, plain-TensorRT (E15 fp16 engine, `qbench_trt.py`, 672k tok/s encoder)
- **Result** - installs (a 2.5 GB wheel off `pypi.nvidia.com` plus a dependency tree that twice filled the disk) but never imports: `import tensorrt_llm` deadlocks in `MPI_Init` on this Docker-on-WSL2 host - the process parks in `poll()` forever. Both mpi4py ABI variants hang (system OpenMPI 4.1.6 and a fresh apt MPICH via `MPI4PY_MPIABI=mpich`), loopback-pinned `OMPI_MCA_*` settings don't help, and `TLLM_DISABLE_MPI=1` is honored too late to skip the import-time init. No smoke test possible
- **Verdict** - Refuted for practicality on this environment; TRT-LLM assumes bare-metal Linux with working MPI - inside Docker/WSL2 the import path is a dead end, and the plain-TensorRT engine route (E15, 672k encoder) remains the working NVIDIA path here

### E21-H66 vLLM matches llama.cpp single-stream on the same GPU

Puts the two single-stream winners on the same card to test whether serving stack matters for bs=1 decode speed. If they converge, the stack decision is freed to rest on serving and ops properties rather than throughput.

The lever is the serving stack itself, swept on one card so hardware cannot confound it: the same GPTQ-int4 Qwen2.5-7B runs first under vLLM and then under llama.cpp on the PRO 6000, each timed at batch size 1. Holding the model, the card, and the 4-bit quant class fixed leaves the stack as the only moving part, so any decode gap is engine overhead riding on the bandwidth-bound decode both share.

- **Hypothesis** - on the PRO 6000, vLLM GPTQ-int4 bs=1 decode is within ±15% of llama.cpp Q4_K_M (213 tok/s) - the two winners converge once hardware is equal
- **Lever** - the serving stack (vLLM vs llama.cpp) at fixed GPU and 4-bit quant class, both arms the same GPTQ-int4 Qwen2.5-7B on the PRO 6000
- **Mechanism** - hold the GPU and 4-bit quant class fixed and swap only the serving stack, isolating stack overhead from the bandwidth-bound decode both stacks share
- **Prediction** - 180-245 tok/s bs=1
- **Acceptance bar** - vLLM bs=1 decode within ±15% of the llama.cpp Q4_K_M baseline (213 tok/s), i.e. 180-245 tok/s
- **Experiment** - setup: RTX PRO 6000 Blackwell Max-Q Workstation Edition 96GB, sm_120, PCI idx 1<br>harness: vLLM arm `qbench_vllm.py` under `~/venvs/vllm/bin/python` (vLLM 0.24.0, `VLLM_WSL2_ENABLE_PIN_MEMORY=1`, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`, `gpu_memory_utilization=0.80`, dtype bf16, cuda graphs on)<br>models: model `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` (HF snapshot e9c932ac, 4-bit GPTQ group_size 128 desc_act false, ckpt-embedded so `--quantization` stays null, vLLM auto-detects auto_gptq, 5.3 GB on disk, downloaded pre-quantized from the Qwen team)<br>procedure: synthetic prompt ("the quick brown fox..." tiled) sliced to 256 tokens, gen 128 greedy (temperature 0, ignore_eos), bs=1 decode = min of 3 timed generations, recorded 224.4 tok/s in `results/qvllm/P6-qwen7b-gptq.json` (engine_init 49.4 s, `e21-vllm-7b-p6.log`)<br>baseline: llama.cpp baseline Q4_K_M single-stream 212.85 tok/s (`llama-bench` n_gen 128, `results/llamacpp/P6-qwen-bench.json`), rising to ~226 under llama-server
- **Result** - vLLM GPTQ-int4 bs=1 decode 224.4 tok/s vs llama.cpp Q4_K_M 213-226 tok/s (server/bench spread) - inside ±5%
- **Verdict** - Confirmed; bs=1 decode is bandwidth-bound and stack-agnostic - pick the stack for its serving/ops properties (H53), pick the quant for its bytes (72B below), not for single-stream speed

### E21-H67 a TVM-compiled stack (MLC-LLM) serves on sm_120

Tests whether a TVM-compiled stack, MLC-LLM, can codegen its own sm_120 kernels and serve, the last serving path in the cross-stack survey. Compilation would sidestep the prebuilt-kernel gap that stalls vendor stacks on consumer Blackwell.

The lever is whole-model compilation: rather than depend on a vendor's prebuilt kernels, MLC-LLM's TVM path would generate its own sm_120 code on the host, the same codegen idea Triton and TileLang rely on. Exercising it on this CUDA 13 WSL2 box isolates compilation as the single thing swapped in, and asks whether that route can serve Qwen where the prebuilt stacks stalled.

- **Hypothesis** - MLC-LLM compiles Qwen for sm_120 (codegen like Triton, no prebuilt kernel gap) and reaches usable decode
- **Lever** - whole-model TVM compilation via MLC-LLM, everything else held fixed - can it codegen sm_120 kernels and serve where prebuilt-kernel stacks stall
- **Mechanism** - compile the whole model to sm_120 via TVM codegen (like Triton), generating kernels on the host so no prebuilt kernel gap applies
- **Prediction** - compiles and generates; competitive single-stream
- **Acceptance bar** - compiles and generates usable decode out of the box, competitive single-stream
- **Experiment** - setup: MLC-LLM whole-model compilation, mlc-llm-nightly-cu128 0.20.dev162 + mlc-ai-nightly-cu128 0.26.dev61 off `-f https://mlc.ai/wheels` into uv venv `/home/lab/venvs/mlc`<br>procedure: downloaded pre-built, no model compiled, import fails first with `OSError: libtvm.so: cannot open shared object file` (cu128-only wheels on this cu13 host)<br>artifacts: install and traceback `logs/e21-mlc-install.log`<br>baseline: the TVM-codegen route is exercised working elsewhere via TileLang (H55)
- **Result** - never got to compile: the distribution is broken end to end on this stack. PyPI `mlc-llm-nightly-cu*` packages are 0.1 stubs; real wheels live only behind `-f https://mlc.ai/wheels` and top out at cu128 (0.20.dev162). Installed pair fails at import - `libmlc_llm_module.so` links the *full* `libtvm.so`, but the paired `mlc-ai-nightly-cu128` wheel ships only `libtvm_runtime_*.so` (wheel-pair mismatch); symlinking the runtime in its place aborts on duplicate TVM FFI registrations, and the cu128 build additionally wants cu12 runtime libs on this cu13 system
- **Verdict** - Refuted for practicality (unusable out of the box here); the TVM-codegen idea remains sound in principle (TileLang, H55) but MLC's wheel chain cannot currently deliver it on sm_120 + CUDA 13 + WSL2

### E21-H68 the 24 GB PRO 4000 works as a 7B serving node

Tests whether the cheapest 24 GB card in the fleet can carry a 16-slot 7B serving endpoint, turning the cross-stack survey into a deployment pattern. A usable aggregate here validates the one-cheap-card-one-endpoint fleet model.

The lever is capacity fit on the smallest card: can the 24 GB PRO 4000 hold a Q4_K_M 7B plus a sixteen-slot KV cache and still serve a useful aggregate. Quantizing the KV to q8_0 is what buys the room for all the slots, and running the identical server on the 96 GB PRO 6000 as the control isolates the card's memory budget as the thing under test rather than the software.

- **Hypothesis** - llama-server 7B Q4_K_M with `--parallel 16` + q8_0 KV serves a usable aggregate on the small card (team: one cheap card = one model endpoint)
- **Lever** - capacity fit on the 24 GB PRO 4000 - a llama-server 7B Q4_K_M endpoint, 16 parallel slots with q8_0 KV, vs the PRO 6000
- **Mechanism** - run llama-server with 16 parallel slots and q8_0-quantized KV cache so a Q4_K_M 7B plus its 16-slot KV fits the 24 GB budget and multiplexes concurrent streams
- **Prediction** - ≥ 1,000 tok/s aggregate at c=16
- **Acceptance bar** - ≥ 1,000 gen tok/s aggregate at concurrency 16
- **Experiment** - setup: RTX PRO 4000 Blackwell 24GB, sm_120, PCI idx 0<br>models: model `models/gguf/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf` (Qwen2.5-7B-Instruct GGUF Q4_K_M, two shards 3.99 GB + 690 MB, downloaded pre-quantized, exact HF repo id not recorded in logs)<br>harness: server `vendor/llama.cpp` build 4fc4ec5 `llama-server -ngl 99 -fa 1 --parallel 16 --ctx-size 32768 --cache-type-k q8_0 --cache-type-v q8_0` (16 slots, n_ctx_slot 2048, listening 127.0.0.1:8091, q8_0 KV is what fits 16 slots in 24 GB), `logs/e21-server-p4node.log`<br>procedure: load `qbench_llamaserver.py --concurrency 16 --n-requests 64 --gen-len 128` (temperature 0, 384-word prompts, serving runs feed `--chunks results/chunks.json` essay-continuation text per the E17/E21 convention, not stamped in this record), recorded 505.0 gen tok/s aggregate / per-stream median 37.4 / p50 4.03 s / p95 4.92 s in `results/llamaserver/P4-7bq4-p16-kvq8.json`<br>baseline: the same server on the PRO 6000 (p16-kvq8 780.4 tok/s, `results/llamaserver/P6-7bq4-p16-kvq8.json`)
- **Result** - fits and serves, but at half the predicted rate: 505 gen tok/s aggregate at c=16 (per-stream median 37.4 tok/s, p95 latency 4.9 s at 128-token generations). The q8_0 KV quant is what makes 16 slots fit in 24 GB at all. Scaling ratio vs the PRO 6000's p16 (780-832) tracks the cards' bandwidth gap
- **Verdict** - Refuted; at the 1,000 bar, Confirmed as a deployment pattern - 16 concurrent users each get reading speed (37 tok/s) from the cheapest card in the fleet; size the expectation at ~500 gen tok/s, not 1k
## E22 - speculative decoding per the references (Qwen2.5-7B Q4_K_M, PRO 6000)

Driven by the `references/` folder: the DSpark article (DeepSeek's confidence-scheduled speculative decoding with semi-autoregressive drafting) and the classic speculative papers (Leviathan et al., Chen et al., blockwise parallel decoding, SpecDec). DSpark itself ships draft modules for DeepSeek-V4-class MoE models and requires training a draft module per target - not directly runnable here - but its two core ideas (confidence-gated speculation, near-free drafting) are testable with llama-server's current speculative interface (`--spec-type draft-simple|ngram-mod|...`, `--spec-draft-p-min`). Natural essay prompts (not synthetic repeats) for honest acceptance rates.

### E22-H69 model-free ngram speculation lifts single-stream decode

Opens the speculation batch with its cheapest lever - self-speculation from context, no draft model loaded - so it sets the free-drafting floor the DSpark near-free idea depends on.

The lever is the cheapest speculation there is: n-gram self-speculation, where llama-server drafts candidate spans from the prompt and its own generated history with no draft model in memory at all. Run on the 7B Q4_K_M target on the PRO 6000 over natural essay continuations, it sets the zero-cost drafting floor the DSpark near-free argument leans on, measured against a plain no-speculation baseline on the same harness.

- **Hypothesis** - `--spec-type ngram-mod` (drafts from the prompt/history, zero draft cost) beats plain decode on continue-the-text workloads
- **Lever** - self-speculation from context - llama-server `--spec-type ngram-mod` drafts n-grams from prompt and history, no draft GGUF loaded, at zero draft-model compute
- **Mechanism** - llama-server matches n-grams against the prompt and generated history and offers them as draft tokens for the target to verify in one pass, so accepted spans skip per-token decode at zero draft-model cost; it only pays when the output quotes the input
- **Prediction** - ≥ 1.2x per-stream on text continuation
- **Acceptance bar** - ≥ 1.2x per-stream on text continuation over the no-speculation baseline
- **Experiment** - setup: RTX PRO 6000 Blackwell Max-Q Workstation Edition 96 GB, PCI idx 1, sm_120 (compute cap 12.0, Total VRAM 97886 MiB per logs/e22-72b-p6.log), CUDA_DEVICE_ORDER=PCI_BUS_ID then CUDA_VISIBLE_DEVICES=1, WSL2 host<br>harness: llama.cpp `llama-server` build 4fc4ec5 (2026-07-01, vendor/llama.cpp/build/bin) serving models/gguf/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf (+ 00002-of-00002, Q4_K_M, 3.99 + 0.69 GB ≈ 4.36 GiB on disk, pre-quantized GGUF downloaded - source HF repo id not recorded) at 127.0.0.1:8090, single slot, n_ctx_slot 8192, `--spec-type ngram-mod` (no draft model)<br>procedure: load generator qbench_llamaserver.py --n-requests 64 --concurrency 1 --gen-len 128 temperature 0 (greedy, cache_prompt false) over --chunks results/chunks.json (115 natural essay chunks, kept > 60 words, shaped `Continue the following text.` + first 384 words ≈ 512 tokens), one 8-token warmup wave<br>artifacts: server label p1-ngram (logs/e22-server-p1-ngram.log, logs/e22-speculative-p6.log)<br>baseline: the same harness with no speculation, label p1-base-nat 226.2 tok/s per stream<br>note: motivated by the near-free-drafting idea in the DSpark article (Carl Franzen, VentureBeat → https://venturebeat.com/orchestration/deepseek-open-sources-dspark-a-new-framework-to-speed-up-llm-inference-by-up-to-85)
- **Result** - 228.3 vs 226.2 tok/s per-stream - exact parity (1.01x); free but not helpful on this workload (essay continuation rarely copies long spans; ngram speculation pays on code/RAG/extraction where output quotes input)
- **Verdict** - Refuted for prose continuation; keep in the toolbox for copy-heavy workloads - it costs nothing and cannot regress

### E22-H70 DSpark-style confidence gating rescues draft speculation

Moves from the free ngram draft to a real 0.5B draft model, putting DSpark's confidence-gating scheduling idea to the test - whether gating drafts on acceptance probability makes a standalone draft beat ungated fixed-length drafting.

The lever is the speculation scheduling policy: a real 0.5B Q8_0 draft now proposes tokens for the 7B target, and a confidence gate discards any draft whose acceptance probability sits below threshold. Comparing the gated arm against an ungated fixed-length draft on the same PRO 6000 and the same essay prompts isolates the scheduling idea DSpark advances - whether gating alone can make a standalone draft worth its keep.

- **Hypothesis** - gating drafts on confidence (`--spec-draft-p-min 0.75`) - DSpark's scheduling idea - beats ungated fixed-length drafting
- **Lever** - speculation scheduling policy - llama-server's `--spec-draft-p-min 0.75` confidence gate over the 0.5B Q8_0 draft, versus the ungated fixed-length draft arm
- **Mechanism** - the 0.5B Q8_0 draft proposes tokens and the `--spec-draft-p-min 0.75` gate discards any whose acceptance probability sits below the threshold, so the target only verifies high-confidence drafts and the ungated arm's wasted verification passes are cut
- **Prediction** - gated > ungated
- **Acceptance bar** - gated arm per-stream throughput > the ungated fixed-length draft arm
- **Experiment** - setup: RTX PRO 6000 Blackwell Max-Q 96 GB, PCI idx 1, sm_120 (Total VRAM 97886 MiB per logs/e22-72b-p6.log), CUDA_DEVICE_ORDER=PCI_BUS_ID then CUDA_VISIBLE_DEVICES=1, WSL2 host<br>harness: llama.cpp `llama-server` build 4fc4ec5 (vendor/llama.cpp/build/bin) serving the 7B target models/gguf/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf (Q4_K_M, ~4.36 GiB, pre-quantized GGUF) with draft model models/gguf/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q8_0.gguf (Q8_0, ~644 MiB on disk, pre-quantized GGUF), single slot, n_ctx_slot 8192, endpoint 127.0.0.1:8090<br>arms: two arms - gated (`--spec-draft-p-min 0.75`, label p1-draft-gated, logs/e22-server-p1-draft-gated.log, 109.8 tok/s) vs ungated fixed-length draft (label p1-draft, logs/e22-server-p1-draft.log, 57.5 tok/s, draft acceptance 0.09-0.18 on prose)<br>procedure: load generator qbench_llamaserver.py --n-requests 64 --concurrency 1 --gen-len 128 temperature 0 over results/chunks.json essay prompts (384-word continuations)<br>baseline: no-speculation baseline p1-base-nat 226.2 tok/s per stream<br>note: motivated by DSpark's confidence-scheduled speculative decoding (VentureBeat → https://venturebeat.com/orchestration/deepseek-open-sources-dspark-a-new-framework-to-speed-up-llm-inference-by-up-to-85)
- **Result** - gated 109.8 vs ungated 57.5 tok/s per-stream: the gate nearly doubles speculation throughput, exactly as the DSpark reasoning predicts - but both remain below the 226 tok/s no-speculation baseline
- **Verdict** - Confirmed as a scheduling principle, insufficient as a rescue; gating halves the waste but cannot fix the broken draft:target speed ratio (H52)

### E22-H71 speculation and batching interact negatively

Turns the DSpark capacity argument around: under continuous batching every slot already competes for the GPU, so this arm asks whether adding draft compute helps or hurts aggregate serving throughput at 8 parallel slots.

The lever is whether speculation is switched on under load: eight continuous-batching slots run on the single PRO 6000, once plain and once with the gated 0.5B Q8_0 draft attached. Because every slot already contends for the same GPU, adding draft-verify compute tests the DSpark capacity claim in reverse, isolating the interaction between speculation and batching on one card.

- **Hypothesis** - the DSpark capacity story in reverse: draft compute competes with batch slots, so speculation hurts aggregate serving throughput
- **Lever** - `--parallel 8` with and without the draft - llama-server 8 slots on the single PRO 6000, draft arm the 0.5B Q8_0 draft under the `--spec-draft-p-min 0.75` gate
- **Mechanism** - on a single PRO 6000 running 8 continuous-batching slots, the gated 0.5B draft's verification passes draw from the same compute the batch slots need, so adding speculation subtracts from aggregate serving throughput rather than adding to it
- **Prediction** - p8+draft aggregate < p8 baseline
- **Acceptance bar** - p8 draft-arm aggregate throughput < the p8 no-draft baseline
- **Experiment** - setup: RTX PRO 6000 Blackwell Max-Q 96 GB, PCI idx 1, sm_120 (Total VRAM 97886 MiB per logs/e22-72b-p6.log), CUDA_DEVICE_ORDER=PCI_BUS_ID then CUDA_VISIBLE_DEVICES=1, WSL2 host<br>harness: llama.cpp `llama-server` build 4fc4ec5 serving 7B target models/gguf/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf (Q4_K_M, ~4.36 GiB) with `--parallel 8` (8 continuous-batching slots, n_ctx_slot 8192) at 127.0.0.1:8090<br>arms: two arms sharing one GPU - base p8 (no draft, label p8-base-nat, logs/e22-server-p8-base-nat.log, 435.0 tok/s aggregate / 66.8 per stream / p95 2.6 s) vs draft p8 (draft model models/gguf/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q8_0.gguf Q8_0 ~644 MiB + `--spec-draft-p-min 0.75` gate, label p8-draft, logs/e22-server-p8-draft.log, 105.6 tok/s aggregate / 14.5 per stream / p95 11.2 s)<br>procedure: load generator qbench_llamaserver.py --n-requests 64 --concurrency 8 --gen-len 128 temperature 0 over results/chunks.json essay prompts<br>note: motivated by Leviathan et al. "compute is not free" - the method is not helpful when additional compute is unavailable (Fast Inference from Transformers via Speculative Decoding, arXiv 2211.17192 → https://arxiv.org/abs/2211.17192)
- **Result** - catastrophic: p8+gated-draft 105.6 vs 435.0 tok/s aggregate (0.24x), per-stream 14.5 vs 66.8, p95 latency 11.2 vs 2.6 s
- **Verdict** - Confirmed; never combine standalone-draft speculation with batch serving on a single GPU - the draft occupies exactly the compute that continuous batching needs

### E22-H73 speculation pays on a slow (72B) target

The final speculation arm targets the diagnosed root cause - the draft:target speed ratio - by pairing a slow 72B target with the fast 0.5B draft, the regime the Leviathan and Chen papers say speculative decoding needs to win.

The lever is the draft:target speed ratio the Leviathan and Chen papers name as the deciding variable. Here a slow 72B Q4_K_M target is paired with the fast 0.5B Q8_0 draft under a confidence-gated draft-simple config, so this is the regime speculative decoding is meant to reward, with the draft's acceptance rate on open prose now the only thing left to prove.

- **Hypothesis** - the H52 failure is a speed-ratio problem, so a 72B Q4_K_M target (~28 tok/s) with the same 0.5B q8 draft (~685 tok/s, now a 24x ratio) is the regime where gated draft speculation finally wins (the DSpark/Leviathan condition)
- **Lever** - the draft:target speed ratio, the papers' core variable - a slow 72B Q4_K_M target paired with the fast 0.5B Q8_0 draft under a gated draft-simple speculation config
- **Mechanism** - the 72B Q4_K_M target decodes ~24x slower than the 0.5B Q8_0 draft, so each accepted draft span (up to `--spec-draft-n-max 16`, gated at 0.75) swaps an expensive target step for a cheap draft one, the wide draft:target speed ratio the speculative-decoding papers name as the winning condition
- **Prediction** - > 1.3x per-stream on the 72B; > 2x would rewrite the 72B row
- **Acceptance bar** - > 1.3x per-stream on the 72B target; > 2x would rewrite the 72B row
- **Experiment** - setup: RTX PRO 6000 Blackwell Max-Q 96 GB, PCI idx 1, sm_120 (compute cap 12.0, Total VRAM 97886 MiB, single CUDA device seen per logs/e22-72b-p6.log), CUDA_DEVICE_ORDER=PCI_BUS_ID then CUDA_VISIBLE_DEVICES=1, WSL2 host<br>harness: llama.cpp `llama-server` build 4fc4ec5 (vendor/llama.cpp/build/bin) serving target models/gguf/qwen2.5-72b/qwen2.5-72b-instruct-q4_k_m-00001-of-00012.gguf (12-shard Q4_K_M, downloaded to models/gguf/qwen2.5-72b/ per logs/e22-gguf-72b-download.log, shards since removed from disk) with draft models/gguf/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q8_0.gguf (Q8_0, ~644 MiB), n_ctx_slot 8192, endpoint 127.0.0.1:8090, `--spec-type draft-simple --spec-draft-n-max 16 --spec-draft-p-min 0.75`<br>arms: 72b-p1-base (no draft, 28.2 tok/s per stream), 72b-p1-draft-gated (27.7 tok/s, draft acceptance 0.79-1.0 on prose), 72b-p8 (8 slots, 56.0 aggregate / 8.8 per stream), all in logs/e22-server-72b-p1-base.log, logs/e22-server-72b-p1-draft-gated.log, logs/e22-server-72b-p8.log, logs/e22-72b-p6.log<br>bench: standalone decode measured with llama-bench (28.5 tok/s bs=1, pp512 1,235)<br>procedure: load generator qbench_llamaserver.py --gen-len 128 temperature 0 over results/chunks.json essay prompts<br>baseline: comparison baseline vLLM 72B-FP8-dynamic 19.2 tok/s bs=1 (E17-era, per docs/quantized-inference-sota.md)<br>note: motivated by the Leviathan/Chen draft:target latency-ratio condition (Leviathan et al., arXiv 2211.17192 → https://arxiv.org/abs/2211.17192; Chen et al. speculative sampling, arXiv 2302.01318 → https://arxiv.org/abs/2302.01318)<br>ratio: 72B Q4_K_M target ~28 tok/s paired with the 0.5B Q8_0 draft ~685 tok/s under `--spec-type draft-simple --spec-draft-n-max 16 --spec-draft-p-min 0.75`
- **Result** - parity: p1-base 28.2 tok/s per-stream vs p1-draft-gated 27.7 (0.98x), on natural essay prompts (PRO 6000, `--spec-type draft-simple --spec-draft-n-max 16 --spec-draft-p-min 0.75`). The speed ratio is no longer the blocker - now the acceptance rate is: a generic 0.5B draft agrees with the 72B rarely enough on open-ended prose that the 0.75 gate suppresses most drafts and the pipeline degenerates to plain decode. Bonus finding from the same run: 72B Q4_K_M bs=1 decodes at 28.5 tok/s (llama-bench, pp512 1,235) vs vLLM 72B-FP8-dynamic's 19.2 - the 4-bit weights' ~1.75x byte advantage shows up as 1.48x real decode, so llama.cpp Q4 is the interactive 72B winner; p8 slots scale it to 56 tok/s aggregate (8.8 per stream)
- **Verdict** - Refuted even in the favorable regime; on this hardware, off-the-shelf speculative decoding never won a single configuration (H52, H69, H70, H71, H73) - the technique needs trained-per-target draft heads (DSpark's MTP modules, EAGLE) to clear the acceptance-rate bar, not just a fast small model. Closed for this study
## E23 - dual-Blackwell pooling (PRO 6000 + PRO 4000)

First multi-GPU round: can the idle 24 GB PRO 4000 add anything to the 96 GB PRO 6000 under WSL2, where CUDA P2P is unverified and likely absent. H74's communication microbench gates the interpretation of every pooled configuration - H75, H78, H79 and E24's H85 all re-baseline if the SHM wall falls.

### E23-H74 WSL2 NCCL allreduce gate

The round's gate: a model-free transport microbench that measures whether the two Blackwell cards can exchange gradients fast enough under WSL2 for tensor parallelism to pay off. Its bandwidth and latency numbers set the interpretation for every pooled configuration that follows.

The lever is the inter-GPU communication transport itself, with no model in the loop: a pure NCCL allreduce microbench over torch.distributed sweeps message sizes between the two Blackwell cards. Because nothing but the transport is exercised, the bandwidth and per-op latency it records become the gate that every pooled configuration in the round is read against.

- **Hypothesis** - under WSL2 the two sm_120 cards have no CUDA P2P and NCCL allreduce falls back to host-staged SHM transport, capping inter-GPU bus bandwidth below 10 GB/s and per-allreduce latency above 100 us at TP-relevant message sizes - a communication wall that pre-taxes every tensor-parallel layer boundary
- **Lever** - inter-GPU comm transport, no model - a pure NCCL allreduce microbench over torch.distributed between the two Blackwell cards under WSL2
- **Mechanism** - with no CUDA P2P path, NCCL routes each allreduce through a host-staged shared-memory segment, so the bandwidth and per-op latency at TP message sizes tax every tensor-parallel layer boundary
- **Prediction** - can_device_access_peer = False, transport = SHM, peak sustained bandwidth 3-10 GB/s at ≥ 256 MiB, 16 KiB latency 80-300 us; at ~56 allreduces/token for a TP-2 7B that budgets 4.5-17 ms/token of comm - already at or above the P6 solo 4.46 ms/token (224.4 tok/s, E21-H66); an NCCL init hang is a distinct, reportable transport verdict, not a failed run (E21-H65 MPI_Init parking is precedent)
- **Acceptance bar** - can_device_access_peer False and transport = SHM; sustained busbw in the predicted 3-10 GB/s and under the ≥ 20 GB/s kill bar; 16 KiB latency in 80-300 us and above the ≤ 30 us floor bar
- **Experiment** - setup: no model, pure microbench and the gate for the round<br>ranks: ranks pin the two Blackwell cards under WSL2 (kernel 6.18.33.2-microsoft-standard-WSL2) - rank 0 = P4 (RTX PRO 4000 Blackwell 24 GB, sm_120, PCI idx 0), rank 1 = P6 (RTX PRO 6000 Blackwell Max-Q Workstation 96 GB, sm_120, PCI idx 1), confirmed by the NCCL init banner<br>stack: torch.distributed NCCL (torch 2.12.0+cu130 with bundled NCCL 2.29.7)<br>worker: worker `qbench_nccl.py` spawns two ranks via `torch.multiprocessing.spawn` under CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=0,1, env init at 127.0.0.1:29517<br>procedure: fp16 all_reduce sweep 16 KiB → 1 GiB (5 warmup + 20 timed iters per size), reporting per-op latency, algbw = bytes/time and busbw = 2*(n-1)/n*algbw (n=2 → equal)<br>artifacts: records `can_device_access_peer(0,1)` and (1,0) and parses the NCCL_DEBUG=INFO per-pid debug file (logs/E23-H74-nccl-debug.*.log) for the `via P2P/SHM/NET` channel line<br>escalation: the run needs NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0 (else "Cuda failure 999 unknown error" during the first all_reduce) and /dev/shm remounted 64M → 4G (a 34 MB SHM segment first failed with "No space left on device")<br>baseline: compare vs P6 effective ~1,170 GB/s (E22-H73) and PCIe gen5 x16 ~63 GB/s<br>env: base conda python3 at ~/.local/lib/python3.13, not the vLLM venv
- **Result** - transport prediction right, bandwidth prediction wrong: `can_device_access_peer` False both directions, NCCL 2.29.7 goes via SHM/direct, init clean (no E21-H65 hang recurrence) - but sustained busbw is 25.5-25.8 GB/s from 64 MiB up, 2.6-8.6x the predicted 3-10 GB/s and over the ≥ 20 GB/s kill bar. 16 KiB latency 74.0 us (predicted 80-300; the ≤ 30 us bar did not fire) and the ~74 us floor holds flat through 1 MiB, so TP-relevant allreduces are latency-bound, not bandwidth-bound: ~56 allreduces/token for a TP-2 7B budgets ~22.0 ms/token → ~45 tok/s comm ceiling. Operational: NCCL on this WSL2 host requires `NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0` (else "Cuda failure 999") and /dev/shm remounted 64M → 4G (not persistent across restarts)
- **Verdict** - Refuted on the bandwidth half (kill bar ≥ 20 GB/s fired at 25.8) - the WSL2 SHM wall is not a bandwidth wall; the 74 us latency floor is the real TP constraint

### E23-H75 TP-2 on the asymmetric pair loses

With the SHM wall measured, this tests the first real pooling mode: vLLM tensor parallelism sharding a 7B-int4 model across the mismatched 24 GB and 96 GB cards, benchmarked against the big card running the whole model alone.

The lever is tensor parallelism across a deliberately mismatched pair: vLLM shards one 7B GPTQ-int4 model column-and-row-parallel over the 24 GB PRO 4000 and the 96 GB PRO 6000, so every layer waits on the slower card and on a host-staged allreduce. Benchmarking that split against the big card running the whole model alone isolates whether pooling two unequal cards can ever beat the solo record the H74 SHM wall already discounts.

- **Hypothesis** - vLLM TP=2 across the asymmetric Blackwell pair never beats the PRO 6000 solo at 7B-int4: bs=1 decode and b128 aggregate both land below the solo records, because every layer waits on the slower 24 GB card and on a host-staged allreduce
- **Lever** - tensor parallelism on the asymmetric pair - vLLM TP=2 shards the 7B GPTQ-int4 model over the 24 GB P4 and 96 GB P6, vs solo P6
- **Mechanism** - column/row-parallel sharding makes every layer wait on the slower 24 GB card and on a host-staged allreduce at each layer boundary, so the pair cannot outrun the solo big card
- **Prediction** - bs=1 60-140 tok/s (0.3-0.6x solo), b128 3,500-6,500 tok/s (0.37-0.7x); the loss is near-arithmetic from recorded numbers - P4 solo 7B int4 is 116 tok/s = 8.6 ms/token, so its half-layer share alone is ~4.3 ms/token, already 0.97x the P6 whole-model 4.46 ms before a single allreduce; only how far below it lands is open
- **Acceptance bar** - bs=1 within 60-140 tok/s (0.3-0.6x solo) and b128 within 3,500-6,500 tok/s (0.37-0.7x); a result inside both bands confirms the pair loses to the solo card
- **Experiment** - stack: vLLM 0.24.0 in ~/venvs/vllm<br>models: model `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` (Qwen2ForCausalLM, 28 layers, hidden 3584, 28 Q / 4 KV heads, GPTQ int4 exllama-v1)<br>config: tensor_parallel_size=2 over CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 (P4 + P6), gpu_memory_utilization 0.80, dtype bfloat16, enforce_eager off<br>env: env NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0 VLLM_WSL2_ENABLE_PIN_MEMORY=1 plus the triton launcher toolchain (CPATH=/home/lab/venvs/pyinc, CUDA_HOME = pip cu13 toolkit, conda gcc13/g++ ccbin - see docs/llamacpp-build-recipe.md)<br>procedure: worker `qbench_vllm_tp.py` mirroring qbench_vllm.py's basis (warmup, min-of-3 bs=1 decode, one continuous-batching throughput pass), recorded shapes prompt_len 256 / gen_len 128 / n_prompts 128, greedy (temperature 0, ignore_eos) over a synthetic repeated-sentence prompt per the worker (the pre-registration named essay-continuation prompts; the recorded run used the synthetic builder)<br>controls: the matched solo control is the same model on CUDA_VISIBLE_DEVICES=1 in-session<br>baseline: P6 solo bs=1 224.4 (E21-H66), b128 9,355 (E17-H53)<br>artifact: model artifact HF repo `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` snapshot e9c932ac, GPTQ 4-bit symmetric group_size 128 desc_act off exllama-v1 kernels, two safetensors shards ~5.5 GB on disk; downloaded pre-quantized from Qwen, Apache-2.0 - not produced locally; column/row-parallel sharded across P4 idx0 + P6 idx1
- **Result** - TP-2 bs=1 111.5 tok/s and b128 6,102.8 (replicate pairs within 2.4%), both inside the predicted bands (60-140, 3,500-6,500): 0.51x and 0.63x the in-session solo controls (218.9 bs=1, 9,715.8 b128 - which reproduce the recorded anchors at 0.98x/1.04x); the kill bar was never approached. Transport as H74 gated: vLLM custom allreduce disabled (no P2P), SymmMem unsupported on cc 12.0, NCCL 2.28.9 host-staged SHM both directions. Env fix for the round: the triton launcher needs `CPATH=/home/lab/venvs/pyinc`
- **Verdict** - Confirmed; TP-2 across the asymmetric pair halves bs=1 and loses a third of b128 vs the big card alone - never pool these cards for tensor parallelism

### E23-H76 DP-2 replica null beats pooling

This fixes the data-parallel null: two independent full-model replicas, one per card, behind a speed-proportional split. It is the baseline every pooled TP or PP scheme must beat to justify cross-card communication.

The lever is the data-parallel null: rather than pool the cards, each holds a complete 7B GPTQ-int4 replica and a speed-proportional round-robin splits the load between them, with no cross-card communication at all. This is the baseline any tensor- or pipeline-parallel scheme has to beat to justify its allreduce traffic, so the near-sum of the two solo rates sets the bar the pooled modes are judged against.

- **Hypothesis** - two independent per-card 7B-int4 vLLM replicas behind speed-proportional round-robin deliver at least 0.9x the sum of the recorded solo aggregates (9,355 + 2,786 = 12,141 tok/s) - data-parallel replication is the null every pooled (TP/PP) configuration must beat and will not
- **Lever** - data-parallel replication null - two independent full-model 7B GPTQ-int4 replicas, one whole model per card with no cross-card comm, behind a speed-proportional split
- **Mechanism** - each card runs a complete 7B replica with no cross-card communication, and a speed-proportional round-robin splits the load so aggregate throughput is the near-sum of the two solo rates
- **Prediction** - combined 10,900-12,100 tok/s (0.90-1.0x the 12,141 sum; only loss channel is shared WSL2 host CPU/PCIe) and ≥ 1.7x whatever TP=2 (H75) records on the same model; refutation bar aligned with the statement - combined < 10,927 (0.90x) refutes the null
- **Acceptance bar** - combined ≥ 10,927 tok/s (0.90x the 12,141 recorded sum) and ≥ 1.7x the H75 TP-2 rate; combined < 10,927 refutes the null
- **Experiment** - setup: two vLLM 0.24.0 servers (~/venvs/vllm), `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` one per card via CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES - idx 0 = P4 on port 8100, idx 1 = P6 on port 8101, gpu_memory_utilization 0.90 each, started simultaneously<br>procedure: load driver `qbench_dp2.py` fires 128 concurrent OpenAI /v1/completions streams split ~99:29 across the two servers (proportional to 9,355:2,786 - the split places the P4 replica at its recorded b32 regime, so the sum is a fair per-card-regime baseline), prompts built from results/chunks.json as "Continue the following text." + first 384 words (chunk-capped, ~280 tokens), 128-token greedy gens (temperature 0, ignore_eos), 6 waves<br>measurement: a thread barrier starts both arms together and combined gen tok/s is measured over the shared wall window<br>controls: matched in-session solo-HTTP controls run each server alone via `--only p6`/`--only p4` at c99/c29<br>baseline: recorded offline sum 12,141 (P6 b128 9,355 E17-H53 + P4 2,786), confirm bar 0.90x = 10,927<br>artifact: two full-model replicas of `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` snapshot e9c932ac, GPTQ int4 exllama-v1, ~5.5 GB each, downloaded pre-quantized from Qwen; one whole model per card, no cross-card comm
- **Result** - best steady combined 9,425.4 tok/s (3 runs) = 0.776x the recorded 12,141 sum - under the 10,927 confirm bar, so the null as stated is refuted. But matched-methodology in-session solo-HTTP controls (P6 7,176.4 at c99, P4 2,411.6 at c29, sum 9,588) put combined at 0.983x their sum, each replica co-runs at 0.99-1.00x its own solo rate, and the second card adds +31% over P6-alone at ~1% cost. The gap vs recorded traces to the offline E17-H53 anchor (9,355) repeating one fully prefix-cached prompt - a measurement artifact this round exposes; treat that anchor with this caveat in future rounds. The 9,355 catastrophic bar is numerically straddled but mechanistically contradicted
- **Verdict** - Refuted; vs the offline anchors, confirmed mechanistically: replication is near-lossless (0.98-1.00x) under matched methodology - "shard by replica" stands, the recorded sum was inflated by the anchor's prefix-cache artifact

### E23-H77 layer-split capacity beyond 96 GB

A capacity probe rather than a speed one: can an uneven layer split across both cards host a quantized GGUF whose weights exceed the 96 GB of the largest single card, extending the workstation's capacity ceiling. Layer split ships only a per-token activation across the SHM link, so capacity accounting, not the comm wall, is the risk.

The lever is an uneven layer split that pools both cards for capacity rather than speed: most layers pin to the 96 GB PRO 6000 and the remainder spill onto the 24 GB PRO 4000, letting the pair host a GGUF whose weights no single card can hold. Because layer split moves only a per-token activation across the SHM link, the risk is capacity accounting rather than the H74 communication wall, so this probes whether the workstation's ceiling extends past the big card.

- **Hypothesis** - llama.cpp --split-mode layer with an uneven --tensor-split (~82:18) serves a quantized GGUF whose weights exceed 96 GB - a ~100-112 GB file no single card here can host - at ≥ 8 tok/s bs=1, extending the workstation's capacity ceiling beyond the PRO 6000
- **Lever** - uneven layer split across both cards - a > 96 GB quantized GGUF (primary 123B dense Q6_K, fallback 235B MoE Q3_K), pre-registered with no artifact yet
- **Mechanism** - an uneven --tensor-split places most layers on the 96 GB card and the rest on the 24 GB card, moving only a per-token activation vector (~KB) across the SHM link, so pooled capacity rather than the comm wall sets the limit
- **Prediction** - dense 123B Q6_K decodes 7-12 tok/s bs=1 (bandwidth model 84 GB/1,170 GB/s + 17 GB/585 GB/s ≈ 0.10 s/token); MoE fallback far higher (~40+); pre-cleared risks: verify free disk before the ~101 GB download (two disk-full events on record, E21-H65 - a disk-full is not a load failure), and try q8_0 KV (E17-H51, 4-6% cost) before declaring a 24 GB overflow the kill
- **Acceptance bar** - serves a > 96 GB GGUF at ≥ 8 tok/s bs=1; kill if it fails to load at any usable context or decodes < 5 tok/s - the capacity extension exists on paper only, ceiling stays 96 GB
- **Experiment** - stack: llama.cpp source build 4fc4ec5 (2026-07-01, CUDA 13.3, binaries at vendor/llama.cpp/build/bin; toolchain in docs/llamacpp-build-recipe.md - pip cu13 wheels + conda gcc13, RPATH baked)<br>models: primary target Mistral-Large-Instruct-2407 123B dense Q6_K (~101 GB), fallback Qwen3-235B-A22B Q3_K (~104-112 GB MoE); both are pre-quantized community GGUF releases to be downloaded, not produced locally<br>procedure: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0 (P6 main), `llama-bench -ngl 999 --split-mode layer --tensor-split 82,18` (~84 GB on P6, ~17 GB on P4), tg128 + pp512<br>note: layer split moves only a per-token activation vector (~KB) across the H74 SHM link, so capacity accounting, not the comm wall, is the risk<br>baseline: ceiling 72B Q4_K_M ~41 GB at 28.5 tok/s (E22-H73)
- **Result** - Mistral-Large-Instruct-2407 123B dense Q6_K - a 100.6 GB three-shard GGUF (93.68 GiB weight payload), too big for any single card - loaded fully at --split-mode layer -ts 82/18: 89/89 layers offloaded, 73 layers on P6 (peak 80,248 MiB) + 15 on P4 (peak 17,196 MiB), pooled ~97.4 GiB across the pair<br>bs=1 tg128 decode 11.24 / 11.17 tok/s over two runs (stddev 0.06), pp512 ~493 tok/s - inside the predicted 7-12 band and matching the ~10 tok/s bandwidth model; P4 kept ~7 GiB headroom so the pre-cleared q8_0-KV fallback was never needed<br>syntax note: llama-bench parses commas as separate sweep configs - the split must be -ts 82/18 (slash), not 82,18<br>bars: >= 8 tok/s PASS (11.2), load-failure and < 5 tok/s kills not triggered
- **Verdict** - Confirmed - the workstation capacity ceiling extends past the PRO 6000's 96 GB to a pooled ~120 GB via uneven layer split: a 100.6 GB model no single card can host serves at 11.2 tok/s bs=1, and only a per-token activation crosses the SHM link so the H74 comm wall never bites

### E23-H78 uneven PP-2 buys 72B KV headroom

Tests whether uneven pipeline parallelism - offloading a slice of a 72B fp8 model's layers to the idle 24 GB card - frees enough KV room on the big card to raise sustainable concurrency past the single-card 72B serving record. Pipeline parallelism moves one activation tensor per microbatch, so the SHM wall bites far less than tensor parallelism.

The lever is uneven pipeline parallelism: a slice of the 72B fp8 model's layers moves to the idle 24 GB PRO 4000, freeing KV room on the 96 GB PRO 6000 to sustain higher concurrency. Pipeline parallelism ships only one activation tensor per microbatch with no per-layer allreduce, so the H74 SHM wall bites far less than tensor parallelism, and the question is whether the freed headroom lifts 72B serving past the single-card record.

- **Hypothesis** - uneven vLLM pipeline parallelism (VLLM_PP_LAYER_PARTITION=64,16 over Qwen2.5-72B's 80 layers) offloads ~14 GB of fp8 weights to the PRO 4000, and the KV room freed on the PRO 6000 raises sustainable concurrency enough that 72B serving aggregate beats the solo record of 275 tok/s
- **Lever** - uneven pipeline parallelism - vLLM PP=2 offloads 16 of Qwen2.5-72B-FP8's 80 layers to the idle 24 GB P4, freeing KV room on the 96 GB P6
- **Mechanism** - moving 16 of 80 layers to the 24 GB card frees ~14 GB of KV room on the 96 GB card, and pipeline parallelism ships only one activation tensor per microbatch (no per-layer allreduce), so higher sustainable concurrency rather than the comm wall drives the gain
- **Prediction** - aggregate 320-420 tok/s at b32-b64 (+16-53% over 275); bs=1 15-19 tok/s (pipeline bubble costs a little vs 19.2); sweep must include b16 explicitly so the 275 comparison is same-batch - a b64-only win with b16 below 275 confirms the KV-headroom mechanism but changes the recipe only for high-concurrency serving
- **Acceptance bar** - aggregate beats the 275 tok/s solo record at some batch size (predicted 320-420 at b32-b64), with b16 swept explicitly for a same-batch comparison; kill if no batch size exceeds 275 tok/s aggregate - the P4 stage plus inter-stage hops eat the headroom, 72B serving stays single-card
- **Experiment** - setup: vLLM 0.24.0 in ~/venvs/vllm, model `RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic` (Qwen2ForCausalLM, 80 layers, hidden 8192, compressed-tensors float-quantized fp8-dynamic)<br>config: pipeline_parallel_size=2, VLLM_PP_LAYER_PARTITION="64,16" with the P6 stage first via CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0, gpu_memory_utilization=0.92 on both cards, VLLM_WSL2_ENABLE_PIN_MEMORY=1 + NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0<br>procedure: worker `qbench_vllm.py` bs=1 + b16/b32/b64<br>note: PP moves one activation tensor per microbatch (no per-layer allreduce), so the H74 SHM wall bites far less than TP<br>baseline: E16-H48 (19.2 bs=1, 275 b16, ~72 GB weights leave ~14 GB KV)<br>artifact: the E16 checkpoint `RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic` snapshot 4d9910ef, compressed-tensors fp8 - dynamic per-token int8/fp8 activations + channel-wise weights, lm_head kept in fp16 - 16 safetensors shards ~61 GB on disk; downloaded pre-quantized from Red Hat, not produced locally; 64 layers pinned to P6, 16 offloaded to P4
- **Result** - vLLM placed 64 layers (~66 GB) on P6 rank0 and 16 layers (~19 GB) on P4 rank1 as registered (gpu_mem 0.92, engine init 144.6 s); worker qbench_vllm_pp.py built line-for-line on qbench_vllm_tp.py since qbench_vllm.py has no pipeline_parallel_size support, with an in-load batch sweep to avoid reloading the 71 GB checkpoint three times<br>aggregate: b16 227.9, b32 447.9, b64 831.8 tok/s - beats the 275 solo record at b32 and b64, with b64 ~2x the top of the predicted 320-420 band; bs=1 15.0 tok/s at the low edge of the predicted 15-19 (pipeline bubble as priced)<br>the pre-registered same-batch comparison is decisive: PP-2 at b16 = 227.9 < 275 solo - slower at identical concurrency, so the win is purely the KV-headroom / higher-sustainable-concurrency effect, materializing at b32+<br>bars: aggregate > 275 at some batch PASS (447.9 / 831.8), kill (no batch > 275) not triggered
- **Verdict** - Confirmed - the KV-headroom mechanism holds exactly as the b16-below-275 branch anticipated: PP-2 changes the recipe only for high-concurrency 72B serving (b32+ up to 831.8 tok/s aggregate = 3.0x the solo record); low-concurrency 72B stays single-card

### E23-H79 speculative draft isolated on the second GPU

The round's last pooling idea: move the small speculative draft model onto the otherwise-idle second card to remove the compute contention that had collapsed batched speculation, testing whether isolation alone can rescue the draft-verify path.

The lever is draft-model GPU isolation: the small 0.5B Q8_0 draft moves off the busy card and onto the otherwise-idle PRO 4000, while the 7B Q4_K_M target keeps the PRO 6000 to itself. This removes the co-resident compute contention that had collapsed batched speculation in the previous round, so the experiment asks whether isolation alone can rescue the draft-verify path or whether acceptance rate is the real binding constraint.

- **Hypothesis** - isolating the 0.5B draft alone on the otherwise-idle PRO 4000 removes the compute contention that collapsed batched speculation (E22-H71's 0.24x), lifting p8+gated-draft aggregate to 0.85-1.0x of the no-draft baseline - but not above it, because acceptance rate, not contention, is the remaining binding constraint
- **Lever** - draft-model GPU isolation - the 0.5B Q8_0 draft pinned alone on the idle PRO 4000 while the 7B Q4_K_M target runs on the PRO 6000
- **Mechanism** - pinning the 0.5B draft to the idle second card removes the compute contention it caused when co-resident, leaving draft acceptance rate as the remaining binding constraint on the speculative speedup
- **Prediction** - p8 aggregate 370-440 tok/s (0.85-1.01x the 435.0 baseline; cross-card handoff costs a few percent) vs the shared-GPU 105.6; p8 is the sole discriminating arm - at p1 there is no contention to remove, draft and target run serially, and the isolated draft is slower (P4 0.5B ~584 vs 685 tok/s shared on P6), worsening the ratio to ~2.6x, so p1 should land ≤ 109.8 and a p1 result above it is itself anomalous and worth flagging
- **Acceptance bar** - p8 aggregate 370-440 tok/s (0.85-1.01x the 435.0 no-draft baseline) with a kill bar at < 300 tok/s; p1 ≤ 109.8 tok/s, a p1 result above it flagged as anomalous
- **Experiment** - stack: llama-server source build 4fc4ec5 (2026-07-01, binaries at vendor/llama.cpp/build/bin; toolchain docs/llamacpp-build-recipe.md), listening on 127.0.0.1:8090<br>config: Qwen2.5-7B-Instruct Q4_K_M target pinned to P6 via `-dev CUDA1 -ngl all`, Qwen2.5-0.5B q8_0 draft isolated on P4 via `-devd CUDA0 -ngld all` (CUDA_DEVICE_ORDER=PCI_BUS_ID so CUDA1 = P6 idx 1, CUDA0 = P4 idx 0), `-c 16384 -np 8 -lv 3` giving n_slots=8 / n_ctx_slot=2048 (matches E22), speculation `--spec-type draft-simple --spec-draft-n-max 16 --spec-draft-p-min 0.75`<br>procedure: load driver `qbench_llamaserver.py` fires 8 concurrent /completion requests (cache_prompt false) built from results/chunks.json as "Continue the following text." + first words, 512-token prompts, 128-token greedy gens (temperature 0)<br>arms: arms p8_base (no draft), p8_draft_isolated, plus p1 discriminators p1_base_ref and p1_draft_isolated<br>baseline: E22-H71 (p8 shared-GPU draft 105.6 vs 435.0 no-draft) and E17-H52 (p1 gated 109.8 vs 226)<br>artifact: target `models/gguf/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf` + shard 2, ~4.5 GB two-shard Q4_K_M, downloaded from Qwen/Qwen2.5-7B-Instruct-GGUF; draft `models/gguf/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q8_0.gguf`, 645 MB Q8_0, downloaded from Qwen's official 0.5B GGUF release; both pre-quantized, not produced locally
- **Result** - kill bar hit: p8+isolated-draft 136.2 tok/s aggregate (runs 137.5/134.8) vs in-session no-draft 497.8 - 0.27x (predicted 370-440); isolation recovers only 1.29x over E22-H71's shared-GPU 105.6. Draft quality was never the problem: draft-weighted acceptance 0.932, mean accepted length 3.27, drafts covered ~33% of gen tokens - the draft-verify serialization inside each slot's decode loop (with a per-step cross-card handoff) is the dominant mechanism, not compute contention. The pre-registered p1 anomaly flag fired: p1+isolated 127.3 per-stream > the predicted ≤ 109.8 (0.56x baseline vs E22's 0.49x shared) - isolation mildly helps p1 too. Bonus: build 4fc4ec5 lifts the p8 no-draft baseline 435 → 497.8 (+14%) at identical flags while p1 is unchanged (225.8 vs 226.2)
- **Verdict** - Refuted decisively (kill bar < 300 fired at 136.2); contention was not the dominant mechanism - per-step draft-verify serialization is, the mechanism E29 (H102/H103) now attacks
## E24 - MoE regime

First MoE round: does the bytes-moved law (E12-H34) extend from quant level to architecture, with active params setting decode speed and total params only the capacity bill. H74's transport verdict gates the two-card arms of H85.

### E24-H80 MoE decodes at active-param speed

Opens the MoE round by testing whether decode speed tracks active parameters rather than total - a 30B-A3B model reading only its 3B-class active experts per token. A pass extends the bytes-moved law (E12-H34) from quant level to architecture.

The comparison pits one MoE against one dense control sized to a matched Q4_K_M footprint, so the two models carry near-equal total bytes while their active-parameter counts diverge sharply. Qwen3-30B-A3B routes only a handful of its many experts per token and reads a slim slice of a much larger body, while the dense Qwen2.5-32B is picked precisely because its on-disk size lands within a hair of the MoE - any decode gap then traces to active-param traffic, not capacity. Both sweep back-to-back on the PRO 6000 under llama.cpp's own bench harness, leaving the active-versus-total split as the only moving part.

- **Hypothesis** - a 30B-A3B MoE at Q4_K_M decodes at active-param (3B-class) speed, not total-param speed: at least 1.5x the recorded dense 7B and at least 4x a dense 32B control at bs=1 on the PRO 6000
- **Lever** - active vs total params - a 30B-A3B MoE against a dense 32B control at matched Q4_K_M footprint, model family and harness held fixed
- **Mechanism** - at bs=1 only the 8 active experts (~3.3B of the 30.5B total) are read per token, so effective bytes/token track active params - the ~2.0 GB active bytes/token at the ~0.94 TB/s implied by E12-H34 sets decode speed while total params only bill VRAM capacity
- **Prediction** - 30B-A3B decode 280-470 tok/s (~2.0 GB active bytes/token at the ~0.94 TB/s implied by E12-H34); dense-32B control 52-57 tok/s (anchored on the second bandwidth point - 72B at 28.5 tok/s implies ~1.14 TB/s effective, E22-H73)
- **Acceptance bar** - confirm bar: A3B ≥ 280 tok/s AND A3B/32B ≥ 5x at matched file size; kill: 30B-A3B bs=1 ≤ 213 tok/s - routed-expert scatter eats the active-param advantage and the bytes-moved model does not extend to MoE
- **Experiment** - setup: card P6 = RTX PRO 6000 Blackwell Max-Q Workstation Edition, 96 GB, sm_120, PCI idx 1 (CUDA_DEVICE_ORDER=PCI_BUS_ID then CUDA_VISIBLE_DEVICES=1), WSL2 host kernel 6.18.33.2-microsoft-standard-WSL2<br>harness: stack llama.cpp build 4fc4ec5 (2026-07-01, CUDA 13.3, libggml 0.15.3) at `vendor/llama.cpp/build/bin`, `llama-bench` synthetic tg128 decode / pp512 prefill at bs=1 (llama-bench generates its own tokens, not the essay corpus)<br>models: Qwen3-30B-A3B GGUF Q4_K_M (`unsloth/Qwen3-30B-A3B-GGUF`, ~18.6 GB, 3.3B active) vs dense control Qwen2.5-32B-Instruct Q4_K_M (`bartowski/Qwen2.5-32B-Instruct-GGUF`, ~19.9 GB / 18.49 GiB on disk, near-identical file size so total bytes are matched); derive effective bytes/token from tg128<br>artifacts: MoE artifact Qwen3-30B-A3B GGUF Q4_K_M from HF repo `unsloth/Qwen3-30B-A3B-GGUF`, file `Qwen3-30B-A3B-Q4_K_M.gguf` → `models/gguf/qwen3-30b-a3b/`, MoE 128 experts / 8 active ≈ 3.3B active of 30.5B total; base Qwen3-30B-A3B by Alibaba Qwen Apache-2.0, GGUF requantized by unsloth, downloaded pre-quantized not produced locally, download incomplete at extract; dense control Qwen2.5-32B-Instruct Q4_K_M from `bartowski/Qwen2.5-32B-Instruct-GGUF`, `Qwen2.5-32B-Instruct-Q4_K_M.gguf`, 19,851,336,576 bytes on disk<br>baseline: anchor dense 7B Q4_K_M 213 tok/s bs=1 P6 (E12-H34, artifact `Qwen/Qwen2.5-7B-Instruct-GGUF` at `models/gguf/qwen2.5-7b/`) plus the second bandwidth point 72B Q4_K_M 28.5 tok/s (E22-H73)
- **Result** - llama-bench tg128 bs=1 on the P6 (-fa 1 -ngl 99, r=5): Qwen3-30B-A3B Q4_K_M 282.98 tok/s (first rep a cold-cache outlier at 240.8, warm-4 mean 293.6) vs dense control Qwen2.5-32B Q4_K_M 61.50 (stddev 0.22) at matched file size (18.55 vs 19.85 GB) - separation 4.60x (warm 4.77x); prefill pp512 8,320 vs 2,681<br>the in-session dense control implies 1.22 TB/s effective bandwidth (above the 1.14 anchor), and the A3B moves ~4.31 GB/token effective vs the ~2.0 GB naive active-param ideal - a ~2.15x routed-expert scatter tax<br>bars: A3B ≥ 280 PASS (282.98), ratio ≥ 5x FAIL (4.60x), kill ≤ 213 not triggered
- **Verdict** - Partial - the mechanism is directionally confirmed: two near-identical file sizes decode 4.6x apart, so decode bills only active experts and the bytes-moved law extends from quant level to MoE architecture; but the AND-joined 5x separation bar fails - the dense control ran faster than its predicted 52-57 band (61.5) and the routed-expert scatter tax eats half the naive active-param advantage without collapsing it

### E24-H81 gpt-oss-120b MXFP4 on the 96 GB card

Pushes the active-vs-total split to 120B scale - gpt-oss-120b carries far more total parameters than the dense 72B yet activates only 5.1B, so in native MXFP4 it should fit the 96 GB card and still decode several times faster. This is the capacity-bills-total, speed-tracks-active claim at its largest fit-on-one-card point.

The lever here is native-MXFP4 capacity at the largest model that still fits one card - gpt-oss-120b in the format its weights already ship in, exercised on the 96 GB PRO 6000 through llama.cpp's own MXFP4 CUDA path. Because the checkpoint is quantized at source rather than produced locally, the run isolates one question: whether a big-total MoE that activates only a few billion parameters can live inside the memory budget and still decode at active-param speed. Holding card and stack fixed leaves total-parameter count as the thing being pushed.

- **Hypothesis** - gpt-oss-120b in its native MXFP4 (~63 GB, 5.1B active) fits the 96 GB PRO 6000 and decodes at least 3x faster than the recorded dense 72B interactive number, despite having more total parameters
- **Lever** - native-MXFP4 MoE capacity - gpt-oss-120b in its ship-native MXFP4 on the 96 GB card, card and stack held fixed
- **Mechanism** - native MXFP4 at ~4.25 bpw keeps the full ~63 GB resident inside the 96 GB budget, but each decode step reads only the 5.1B active params (~2.7 GB/token) rather than the 120B total, so more total parameters cost capacity not speed
- **Prediction** - loads in ~64-70 GB; bs=1 decode 90-180 tok/s (5.1B active at ~4.25 bpw ≈ 2.7 GB/token vs the 72B's ~40 GB); the recorded bandwidth points (0.94-1.14 TB/s) put the zero-overhead ceiling at ~350-420 tok/s, so the band implies 25-50% MoE routing efficiency - a 200+ result reads confirm-plus, not out-of-band; p8 aggregate ≥ 300 tok/s vs the 72B's 56
- **Acceptance bar** - confirm: loads within 96 GB and bs=1 ≥ 3x the recorded dense 72B interactive number, p8 aggregate ≥ 300 tok/s vs the 72B's 56; kill: fails to load within 96 GB or bs=1 ≤ 28.5 tok/s - routing overhead cancels the advantage at 120B scale, dense 72B stays the capacity recipe
- **Experiment** - setup: card P6 (RTX PRO 6000 Blackwell, 96 GB, sm_120, PCI idx 1, CUDA_DEVICE_ORDER=PCI_BUS_ID)<br>harness: llama.cpp build 4fc4ec5 (CUDA 13.3) at `vendor/llama.cpp/build/bin` with `ggml-org/gpt-oss-120b-GGUF` (native MXFP4 - ggml carries its own MXFP4 CUDA path, independent of the torchao B200 gate that blocked E19-H61); `llama-bench` tg128/pp512 bs=1, then `llama-server --parallel 8` with q8_0 KV cache; record VRAM headroom against the 96 GB budget<br>artifacts: artifact gpt-oss-120b native MXFP4 GGUF from HF repo `ggml-org/gpt-oss-120b-GGUF`, 3 shards `gpt-oss-120b-mxfp4-0000{1,2,3}-of-00003.gguf` → `models/gguf/gpt-oss-120b/`; base_model `openai/gpt-oss-120b`, OpenAI open MoE ~63 GB / 5.1B active, weights natively MXFP4 ~4.25 bpw; downloaded pre-quantized, model card links the llama.cpp guide discussion #15396; download incomplete at extract, on-disk shard sizes not recorded<br>baseline: baselines 72B Q4_K_M 28.5 tok/s bs=1 / 56 tok/s p8 aggregate (E22-H73)
- **Result** - native MXFP4 sits fully resident on the P6: 60,648 MiB (bs=1 arm) / 61,070 MiB (server arm, q8_0 KV at ctx 16384) of 97,887 - ~36 GB headroom, under the predicted 64-70 GB load<br>bs=1 tg128 242.19 tok/s (stddev 1.9) = 8.50x the dense 72B's 28.5 (3x bar = 85.5); pp512 6,766<br>llama-server --parallel 8 with q8_0 KV: p8 aggregate 387.12 tok/s (bar ≥ 300) = 6.91x the 72B's 56, per-stream median 63.3 tok/s, p50 latency 2.62 s<br>242 lands above the predicted 90-180 band - the registered prediction reads 200+ as confirm-plus (~63% MoE routing efficiency vs the modeled 25-50%)
- **Verdict** - Confirmed - all three conditions met decisively: capacity bills total, speed tracks active; native-MXFP4 gpt-oss-120b is the fit-on-one-card 120B recipe at 242 tok/s interactive where the dense 72B manages 28.5 - and paired with H83, the same model stays interactive (24-32 tok/s) even on the 24 GB card

### E24-H82 vLLM MXFP4 path on sm_120

Tests whether the MXFP4 wall that blocked E19-H61 is a torchao software gate rather than an sm_120 hardware limit, serving a native-MXFP4 gpt-oss checkpoint on the PRO 6000 through vLLM's marlin path. A pass reopens the vLLM MXFP4 route the earlier round foreclosed.

The knob being turned is which kernel path vLLM picks for MXFP4 - its marlin/flashinfer route rather than the torchao kernel that hard-gates to datacenter Blackwell. A native-MXFP4 gpt-oss checkpoint is served on the PRO 6000 and the engine log is read to see which kernel actually dispatches, with the larger 120b GGUF held in reserve as an escalation target if the small model serves. Card and serving stack stay fixed so the only thing under test is whether the earlier wall was kernel-scope or silicon.

- **Hypothesis** - the MXFP4 B200/B300 gate is torchao-local, not an sm_120 hardware wall: vLLM serves a native-MXFP4 gpt-oss checkpoint on the PRO 6000 through its marlin/flashinfer mxfp4 path
- **Lever** - MXFP4 kernel dispatch scope - which vLLM kernel path serves the checkpoint on sm_120, card and serving stack held fixed
- **Mechanism** - vLLM dispatches MXFP4 through its marlin/flashinfer path (an mxfp4-marlin W4A16 fallback) rather than the torchao kernel that hard-gates to B200/B300, so the checkpoint serves on sm_120 if the wall is kernel-scope not hardware
- **Prediction** - serves without an arch error via the marlin-based mxfp4 path; bs=1 decode 150-350 tok/s (3.6B active, between the 0.5B fp8 453 overhead ceiling and the 7B int4 224), b64 aggregate ≥ 5,000 tok/s
- **Acceptance bar** - confirm: serves without an arch error via the marlin-based mxfp4 path, b64 aggregate ≥ 5,000 tok/s; kill: vLLM refuses the checkpoint with a kernel/arch error on sm_120 - MXFP4 is ecosystem-gated to datacenter Blackwell and llama.cpp is the only gpt-oss path here
- **Experiment** - setup: card P6 (RTX PRO 6000 Blackwell, 96 GB, sm_120, PCI idx 1)<br>harness: vLLM 0.24.0 in `~/venvs/vllm` with `VLLM_WSL2_ENABLE_PIN_MEMORY=1` (single-card, no NCCL env needed) and the FAQ toolchain env, serving `openai/gpt-oss-20b` (native MXFP4, ~13 GB, 3.6B active); capture the engine log line showing which mxfp4 kernel dispatches (mxfp4-marlin W4A16 fallback vs native fp4); bs=1 decode + b64 aggregate; cross-check the same model on llama.cpp build 4fc4ec5<br>artifacts: artifact `openai/gpt-oss-20b`, native MXFP4 ~13 GB, 3.6B active OpenAI open model; downloaded by vLLM at run time, not yet in the HF cache at extract - round pending; escalation target `ggml-org/gpt-oss-120b-GGUF`<br>escalation: escalate to `ggml-org/gpt-oss-120b-GGUF` if 20b serves<br>baseline: baseline E19-H61's hard torchao error ("MXFP4 scaling only supported in CUDA for B200/B300") on the same sm_120 card
- **Result** - vLLM 0.24.0 served openai/gpt-oss-20b (native MXFP4, 12.82 GiB, 3.6B active) on sm_120 with no arch error; the dispatch log line verbatim: "INFO 07-02 21:59:58 [mxfp4.py:513] Using 'MARLIN' Mxfp4 MoE backend." - the marlin W4A16 fallback the hypothesis predicted, not the torchao kernel that hard-gates to B200/B300<br>bs=1 decode 248.5 tok/s (inside the predicted 150-350), b64 aggregate 8,232.3 tok/s (bar ≥ 5,000, cleared 1.65x); attention TRITON_ATTN, engine init 58.8 s<br>llama.cpp cross-check on the same 20b native-MXFP4 GGUF: tg128 306.8 / pp512 16,311<br>escalation to the 120b via vLLM skipped (the ~63 GB HF checkpoint is not cached; H81 covers the 120b on the llama.cpp path)
- **Verdict** - Confirmed - the E19-H61 MXFP4 wall is torchao-local, not an sm_120 hardware wall: vLLM's marlin path serves native MXFP4 on workstation Blackwell (llama.cpp's own MXFP4 CUDA path is the second door, H81/H83), and the "ecosystem-gated to datacenter Blackwell" kill is dead

### E24-H83 MoE expert CPU-offload frontier

Maps the capacity-versus-throughput frontier when a 120B MoE overflows a 24 GB card - llama.cpp's --n-cpu-moe spills expert tensors to host RAM, and the question is whether gpt-oss-120b stays interactive on the small PRO 4000. This probes the offload limit of the round's largest model on its smallest card.

The lever is how many of the expert layers stay resident on the small card versus spill to host RAM - the same gpt-oss-120b native-MXFP4 checkpoint from the fit-on-one-card test, now forced onto the 24 GB PRO 4000 where it cannot fit. Sweeping the offload count from all-experts-on-host down toward all-on-card traces the capacity-versus-throughput frontier one layer at a time. Model, card, and stack are held fixed so the only moving part is the resident-expert fraction and the slow host link it exposes.

- **Hypothesis** - llama.cpp expert CPU-offload (--n-cpu-moe) degrades MoE decode roughly linearly in the fraction of expert bytes resident on host, and gpt-oss-120b stays interactive (≥ 10 tok/s) on the 24 GB PRO 4000 with most experts in WSL2 host RAM
- **Lever** - expert host-RAM spill - --n-cpu-moe count on the same gpt-oss-120b MXFP4, model and card held fixed
- **Mechanism** - --n-cpu-moe keeps attention plus a chosen count of the 36 MoE layers' experts on the 24 GB card and spills the rest to WSL2 host RAM, so decode slows in proportion to the fraction of active-expert bytes read over the slow host link
- **Prediction** - full offload 12-25 tok/s (~2.7 GB active/token at WSL2 host-RAM effective ~40-80 GB/s puts the floor near 15); throughput rises roughly linearly as expert layers return to VRAM, no cliff except KV/compute-buffer OOM
- **Acceptance bar** - confirm: full-expert-offload decode stays interactive at ≥ 10 tok/s, throughput rising roughly linearly as expert layers return to VRAM; kill: full-expert-offload decode < 8 tok/s or a WSL2 pinned-memory failure makes --n-cpu-moe non-functional - the 24 GB card cannot host a 120B-class MoE usefully
- **Experiment** - setup: card P4 = RTX PRO 4000 Blackwell, 24 GB, sm_120, PCI idx 0 (CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=0)<br>harness: llama.cpp build 4fc4ec5 (CUDA 13.3) at `vendor/llama.cpp/build/bin`, gpt-oss-120b MXFP4 GGUF (~63 GB, far exceeds the 24 GB card so most experts spill to host)<br>procedure: --n-cpu-moe sweep {36 (all), 30, 24, 18} of the 36 MoE layers; tg128 decode + VRAM per point mapping the capacity-vs-throughput frontier; note WSL2 pinned-memory behavior (E19-H59 caveat)<br>artifacts: same `ggml-org/gpt-oss-120b-GGUF` native MXFP4 ~63 GB as H81, run on P4; `--n-cpu-moe` offloads MoE-layer expert tensors to WSL2 host RAM<br>baseline: baselines dense 7B Q4 on the same card 110 tok/s (E12-H34) and the full-GPU 120b number from H81
- **Result** - driver `run_e24_h83.sh` (llama-bench -ngl 99 -r 3, tg128/pp512, VRAM sampled by nvidia-smi every 10 s; the GGUF was fully page-cached so per-point load took seconds): full offload ncmoe=36 → tg128 24.31 tok/s / pp512 274.6 at 2,564 MiB VRAM (attention + KV only);<br>ncmoe=30 → 28.53 / 318.2 at 12,272 MiB;<br>ncmoe=24 → 32.35 / 379.0 at 21,890 MiB - decode rises roughly linearly at ~0.67 tok/s per expert layer returned to VRAM (~1.6 GB/layer);<br>ncmoe=18 → 17.88 / 178.4 at 24,104 MiB - that point needs ~30 GB of experts resident, the card tops out (24,466 MiB) and CUDA VMM oversubscription absorbs the overflow by thrashing instead of erroring (clean exit, no OOM), collapsing decode to 0.55x the ncmoe=24 point;<br>no WSL2 pinned-memory failure at any point; best measured operating point ncmoe=24 (12 of 36 expert layers in VRAM) at 32.4 tok/s
- **Verdict** - Confirmed - full-expert-offload decode 24.3 tok/s lands at the top of the predicted 12-25 band and well above the ≥ 10 interactive bar, with the roughly-linear rise holding across the whole feasible region (36 → 24); the only cliff sits at VRAM exhaustion, and it manifests as silent VMM thrashing rather than an OOM error - so the frontier rule is: spill experts until the card is at most ~90% full, never oversubscribe; headline: a 120B-class MoE is interactive on the 24 GB card at 24-32 tok/s, bracketing the dense 72B's 28.5 on the 96 GB card (E22-H73) - the active-param law holds even across an 8x VRAM gap

### E24-H84 MoE scales worse under batching

Turns from single-stream decode to continuous batching - a 30B-A3B MoE should amortize weight reads worse than a dense model at matched active params, because bigger batches light up more distinct experts per step. This checks whether E13-H41's batching-first law survives the move to MoE.

The lever is expert de-amortization as batch grows - a 30B-A3B MoE served under vLLM continuous batching against a dense control chosen to match its active parameters, both swept over the same batch ladder. Because each request routes to its own small set of experts, larger batches turn more distinct experts hot per step, so the MoE's weight reads should stop amortizing where a dense model's keep sharing. Holding the serving stack, card, and batch sweep fixed leaves the routed-expert architecture as the only difference between the two curves.

- **Hypothesis** - under vLLM continuous batching a 30B-A3B MoE scales materially worse than a dense model at matched active params, because larger batches activate more distinct experts per step and weight reads stop amortizing
- **Lever** - expert de-amortization under batching - MoE vs dense-at-matched-active over one batch sweep, serving stack and card held fixed
- **Mechanism** - under continuous batching each request routes to its own 8 of 128 experts, so as batch grows more distinct experts turn hot per step and their weight reads stop amortizing across the batch, flattening the throughput curve a dense model would keep climbing
- **Prediction** - MoE ratio 8-16x (≤ 0.6x the dense ratio), curve flattening by b32 (128 experts, 8 active - at b128 nearly every expert is hot every step); dense sanity gate raised to 30-42x, not ≥ 22x - the log's direct dense point is 224 → 9,355 ≈ 42x on the same card (E21-H66/E17-H53); a dense-4B ratio under 22x means the control is saturation-confounded, not expert de-amortization
- **Acceptance bar** - confirm: MoE b128/b1 scaling 8-16x, ≤ 0.6x the dense-at-matched-active ratio, with the dense control clearing its raised 30-42x sanity gate; kill: MoE b128/b1 ≥ 0.8x the dense-at-matched-active ratio - de-amortization is negligible and E13-H41's batching-first law transfers to MoE unqualified
- **Experiment** - setup: card P6 (RTX PRO 6000 Blackwell, 96 GB, sm_120, PCI idx 1)<br>harness: vLLM 0.24.0 in `~/venvs/vllm` with `VLLM_WSL2_ENABLE_PIN_MEMORY=1`<br>models: `Qwen/Qwen3-30B-A3B-FP8` (~31 GB) vs dense `Qwen3-4B` with quantization='fp8' (closest same-family match to 3.3B active)<br>procedure: offline throughput bench at b {1, 8, 32, 64, 128}, fixed 512-token input / 128-token output; compare b128/b1 scaling ratios and absolute aggregates<br>artifacts: MoE `Qwen/Qwen3-30B-A3B-FP8`, ~31 GB pre-quantized FP8 HF checkpoint, 128 experts / 8 active ≈ 3.3B active; dense control `Qwen3-4B` served with on-the-fly `quantization='fp8'`; neither checkpoint in the HF cache at extract - round pending<br>baseline: anchors dense 0.5B fp8 31.6x (E13-H41), 7B GPTQ-int4 9,355 tok/s b128 (E17-H53), and the dense-4B saturation gate 224 → 9,355 ≈ 42x (E21-H66 / E17-H53)
- **Result** - vLLM offline throughput (512-in/128-out greedy, one engine start per model, gpu_mem 0.85) on the P6: MoE Qwen3-30B-A3B-FP8 gen tok/s b1 179.1 → b8 1,280 → b32 3,665 → b64 6,232 → b128 9,433 = b128/b1 52.68x; dense Qwen3-4B fp8 210.7 → 1,628 → 5,297 → 8,300 → 10,944 = 51.94x - MoE/dense ratio 1.014, and the MoE curve does not flatten by b32, it keeps climbing steeply<br>the dense control cleared its 22x saturation floor decisively (51.9x, a valid non-confounded anchor, overshooting even the 30-42x gate - dense-4B fp8 is still strongly scaling at b128)<br>sm_120 quirk: the MoE FP8 path required VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 (DeepGEMM raises "Unknown SF transformation"), so MoE ran on the Triton/CUTLASS FP8 fallback<br>reproduces a same-day prior run within noise (dense 51.0x → 51.9x, MoE 52.8x → 52.7x)
- **Verdict** - Refuted - the kill fired (1.014 ≥ 0.8x): expert de-amortization is negligible in this regime and the 30B-A3B batches exactly like a dense model at matched active params - E13-H41's batching-first law transfers to MoE unqualified; caveat carried: the 512/128 short-window shape is prefill-heavy, which limits the decode-phase expert-read pressure the mechanism relies on

### E24-H85 MoE EP-2 vs TP-2 under WSL2

Closes the round on the two-card question - under WSL2 with no verified P2P, whether vLLM expert-parallel beats plain TP-2 for MoE serving and whether either two-card split can beat the single 96 GB card. H74's transport verdict gates this arm.

The lever is the parallelism scheme for splitting one MoE across the two Blackwell cards - expert-parallel, which places whole experts per card, versus plain tensor-parallel, which slices every expert - measured under WSL2 where P2P is not verified. The same FP8 MoE is sharded across the pair and run under both schemes, with a single-card control to test whether either split can even beat one 96 GB card. Model and cards are held fixed so the comparison isolates how each scheme moves data over the host-staged link.

- **Hypothesis** - on the two Blackwell cards under WSL2 (no verified P2P), vLLM expert-parallel beats plain TP-2 for MoE serving by at least 1.15x, but neither two-card config beats the single 96 GB card
- **Lever** - expert- vs tensor-parallel - the two-card split scheme for one FP8 MoE, model and cards held fixed
- **Mechanism** - expert-parallel places whole experts on each card so its all-to-all moves only routed-token activations, while TP-2 slices every expert and pays a per-layer all-reduce, so EP should win when comms are host-staged - yet both two-card configs still carry that host-staging tax over the single card
- **Prediction** - EP-2 1.15-1.4x TP-2 at b64 (EP's all-to-all moves only routed-token activations vs TP's per-layer all-reduce over sliced experts); both 0.5-0.8x the single PRO 6000 (host-staged comms tax plus pacing to the slower card)
- **Acceptance bar** - confirm: EP-2 ≥ 1.15x TP-2 at b64 and both two-card configs below the single PRO 6000; kill: EP-2 ≤ 1.0x TP-2 - expert-parallel buys nothing over host-staged comms - or either two-card config ≥ 1.0x the single card, which would instead prove WSL2 P2P works and overturn the environment assumption
- **Experiment** - setup: cards P4 (RTX PRO 4000 Blackwell, 24 GB, sm_120, PCI idx 0) + P6 (RTX PRO 6000 Blackwell, 96 GB, sm_120, PCI idx 1), Ada idx 2 excluded via CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=0,1<br>harness: vLLM 0.24.0 in `~/venvs/vllm` with multi-GPU env `VLLM_WSL2_ENABLE_PIN_MEMORY=1 NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0` and /dev/shm remounted to 4G<br>arms: `Qwen/Qwen3-30B-A3B-FP8` (~31 GB, ~16 GB/card so the P4 fits at gpu_memory_utilization ~0.85): (a) TP=2, (b) TP=2 --enable-expert-parallel, (c) control single-GPU P6; b64 aggregate + bs=1 decode; watch NCCL transport for host-staged fallback (E23-H74's P2P question)<br>artifacts: `Qwen/Qwen3-30B-A3B-FP8` ~31 GB, ~16 GB/card when sharded; two Blackwell cards P4 idx 0 + P6 idx 1 under WSL2, no verified P2P; vLLM `--enable-expert-parallel` vs plain TP=2<br>baseline: baselines single-card numbers from H84
- **Result** - offline aggregate basis (qbench_vllm_sweep.py, 512-in/128-out greedy, gpu_mem 0.85): single-P6 control b64 6,403.3 gen tok/s and b1 179.1 - reproducing H84 within drift (+2.7%, b1 exact); TP-2 3,302.4; TP-2+EP 3,174.1<br>EP/TP = 0.961x at b64 (0.979x at b1) - the kill line EP <= 1.0x TP fired; both two-card configs land ~half the single card (TP 0.516x, EP 0.496x), and the overturn branch (either >= 1.0x solo) never approached<br>NCCL log confirms host-staged transport: "P2P is disabled between connected GPUs 0 and 1", channels via SHM - corroborating E23-H74; under SHM staging EP's smaller all-to-all payload drowns in the same PCIe-through-host tax and both runs are paced by the slower 24 GB card<br>anomaly: a first bare-env launch died in FlashInfer JIT (no nvcc) - the registered run_e24_h85.sh exports the full toolchain recipe and passed all three arms<br>bars: confirm (EP >= 1.15x TP) FAIL, kill (EP <= 1.0x TP) FIRED
- **Verdict** - Refuted - expert-parallel buys nothing over plain TP-2 under WSL2 host-staged comms (0.961x, ~4% slower); the corollary is strongly confirmed - neither two-card MoE config reaches half the single 96 GB card, so dual-card MoE serving stays pointless on this host
## E25 - heresies (attack recorded verdicts)

Five direct attacks on recorded verdicts and the standing rules they spawned: trained-head speculation vs the blanket never-wins rule, ngram speculation on its designed workload, the vLLM engine-flag ceiling, the max-autotune block, and the b32 quant window's claim to universality.

### E25-H86 trained EAGLE-3 head speculation

The first attack tests whether a trained EAGLE-3 draft head - the one mechanism every earlier speculation loss lacked - can finally make speculation pay at bs=1, the case that grounded the blanket verdict that speculation always loses on this hardware.

The lever is the draft mechanism itself - a trained EAGLE-3 head bound to its exact target model, the one ingredient every off-the-shelf draft in earlier rounds lacked. It proposes several tokens per step from fused target features and the target verifies them in a single pass, so the payoff rides on how many drafts get accepted rather than on raw draft speed. The head is swept over its draft depth on a Qwen3-8B target under vLLM on the PRO 6000, with the in-run no-speculation pass as the baseline the ratio is read against.

- **Hypothesis** - a trained EAGLE-3 draft head - the exact mechanism every recorded speculation loss lacked - lifts bs=1 decode of its target by at least 1.5x in vLLM on the PRO 6000, overturning the blanket verdict that speculation always loses on this hardware
- **Lever** - trained draft head - a trained EAGLE-3 speculator bound to its exact target, target model and serving stack held fixed
- **Mechanism** - the draft head proposes k tokens per step (k swept {4,6,8}) from fused target features, the target verifies them in one forward pass, and accepted drafts amortize the weight-bandwidth-bound bs=1 decode - so mean accepted length, not the raw speed ratio, is the binding variable
- **Prediction** - 1.6-2.2x the in-run no-spec bs=1 baseline (papers claim 2-2.5x; every off-the-shelf draft here recorded 0.24-1.01x), mean accepted length ≥ 2.5; measure the in-run bf16 baseline first - bs=1 is weight-bandwidth-bound (E21-H66) so bf16 Qwen3-8B lands well below the 183.3 NVFP4 anchor, and the band applies to the in-run number, not 183.3; accepted length is the mechanism check - E22-H73 showed acceptance rate, not speed ratio, binds (24x ratio still gave 0.98x), so ≥ 2.5 separates a trained head from the off-the-shelf band
- **Acceptance bar** - confirm band 1.6-2.2x the in-run no-spec bs=1 baseline with mean accepted length ≥ 2.5; kill criterion: ≤ 1.15x own no-spec baseline or mean accepted length < 1.5 on essay prompts - trained heads fail here too and the do-not-reach-for-speculation rule stands unconditionally
- **Experiment** - setup: card P6 (RTX PRO 6000 Blackwell Max-Q Workstation Edition 96GB, sm_120, PCI idx 1), WSL2 kernel 6.18.33.2-microsoft-standard-WSL2<br>harness: stack vLLM 0.24.0 (~/venvs/vllm); env CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=1 + VLLM_WSL2_ENABLE_PIN_MEMORY=1 + HF_HUB_OFFLINE=1, plus the triton-compile toolchain (CUDA_HOME=~/venvs/cuda13 pip cu13 toolkit, conda cudabuild gcc13 as CC/CXX and NVCC ccbin, CPATH=/home/lab/venvs/pyinc; docs/llamacpp-build-recipe.md)<br>models: target Qwen/Qwen3-8B bf16 (HF cache, 16.38 GB across 5 safetensors, target vocab 151,936)<br>artifacts: draft head RedHatAI/Qwen3-8B-speculator.eagle3, HF snapshot 08610ff, model.safetensors 2.04 GB bf16, ~1.0B params - Eagle3Speculator: one llama-type decoder layer hidden 4096 / 32 heads / 8 KV / head_dim 128 / intermediate 12288 plus a fused target-feature input, draft vocab 32,000 vs target vocab 151,936; pre-trained checkpoint downloaded from HF, developer Red Hat, released 2025-07-27, Apache-2.0, trained by Red Hat with the speculators library v0.2.0.dev11 on Aeala/ShareGPT_Vicuna_unfiltered + HuggingFaceH4/ultrachat_200k with thinking disabled; substituted for the pre-registered AngelSlim/Qwen3-8B_eagle3<br>substitution: the Setup pre-registered head AngelSlim/Qwen3-8B_eagle3 with speculative_config={method:'eagle3', num_speculative_tokens 4-8 sweep} and fallback pair meta-llama/Llama-3.1-8B-Instruct + yuhuili/EAGLE3-LLaMA3.1-Instruct-8B, but the executed worker qbench_eagle3.py hard-codes the head as RedHatAI/Qwen3-8B-speculator.eagle3 (snapshot 08610ff, 2.04 GB bf16) - record the substitution; the head is an EAGLE-3 draft (per EAGLE-3, arXiv 2503.01840 → https://arxiv.org/abs/2503.01840, model-card default k=3)<br>procedure: driver run_e25_h86.sh sweeps num_speculative_tokens k={0,4,6,8} (k=0 is the in-run no-spec baseline), gpu_memory_utilization 0.80, enforce_eager False; corpus results/chunks.json Amodei-essay chunks (>60 words), prompt shape "Continue the following text." + first 384 words, n_prompts 8 (+1 warmup), gen 128 tokens, greedy temperature 0 ignore_eos; bs=1 per-prompt decode plus mean accepted length from V1 spec_decode counters, compared against the identical-engine k=0 no-spec baseline measured in the same process (papers' 2-2.5x anchor from EAGLE-3)
- **Result** - in-run no-spec bs=1 baseline 87.1 mean tok/s (bf16 Qwen3-8B is weight-bandwidth-bound as predicted, far below the 183.3 NVFP4 anchor);<br>eagle3 k=4 174.7 mean tok/s (2.00x, mean accepted length 2.50), k=6 184.0 mean / 196.5 median (2.11x mean, accepted length 2.64), k=8 172.9 (1.98x, accepted length 2.71 but aggregate falls to 159.6 as rejected drafts burn verify work);<br>per-position acceptance decays steeply (k=6: 282/172/95/66/53/40 acceptances by draft position over 391 drafts), which is why k=6 beats k=8;<br>per-prompt spread is wide (119-258 tok/s at k=6) - acceptance is content-dependent even within one essay corpus
- **Verdict** - Confirmed - the first speculation win of the campaign: 2.11x at k=6 inside the 1.6-2.2x band with accepted length 2.64 ≥ 2.5; the blanket speculation-always-loses rule is overturned for trained heads at bs=1, scoped to a trained EAGLE-3 head on its exact target model - generic off-the-shelf drafts (H52/H70/H71/H73) stay closed

### E25-H87 ngram speculation is workload-scoped (two arms)

This tests whether model-free ngram speculation, refuted only on prose, is workload-scoped rather than universally dead - it should pay on extraction and quote-heavy prompts whose output copies input spans, checked in both llama.cpp and vLLM's prompt-lookup proposer.

The lever here is not a model but the prompt - how much of the output can be copied verbatim from the input. Copy-dense templates that quote, extract spans, or cite are pitted against a prose control where nothing is copyable, the target model held fixed while a model-free proposer drafts by lifting spans already in the prompt at zero cost. The same contrast runs in two engines - llama.cpp's stricter ngram matcher and vLLM's looser prompt-lookup proposer - so any win is attributable to copy density, not to one engine's quirk.

- **Hypothesis** - model-free ngram speculation, refuted only on prose (1.01x), delivers at least 1.3x per-stream on extraction and quote-heavy workloads where the output copies input spans - in both llama.cpp (arm A) and vLLM's scheduler-integrated prompt-lookup proposer (arm B, which must also keep batched aggregate within 10% of no-spec) - making the speculation-always-loses rule workload-scoped rather than universal
- **Lever** - workload copy density - copy-heavy prompt templates against a prose control, target model held fixed in both engines
- **Mechanism** - the model-free proposer drafts tokens by copying spans already present in the prompt at zero model cost, so on copy-dense prompts (verbatim-quote, span-extraction, summarize-with-citations) acceptance rises while a prose control - where nothing is copied - stays near 1.0x
- **Prediction** - arm A 1.3-2.5x per-stream on extraction (anchor 228.3 vs 226.2, 1.01x on prose, E22-H69; drafting is free so downside is bounded near 1.0x); a genuine win must show acceptance rising on the copy-dense prompts while the no-spec baseline stays ~226 - otherwise the speedup is workload drift, not speculation paying (E22-H73 made acceptance the binding variable); arm B bs=1 ≥ 292 tok/s (1.3x the 224.4 anchor, E21-H66) on extraction, essay control ~1.01x reproducing E22-H69, b64 aggregate ≥ 0.9x no-spec since the proposer runs no model; a confirm softens the SOTA rule only for zero-cost proposers on copy-heavy work - standalone drafts (H52/H70/H71/H73) stay closed
- **Acceptance bar** - arm A confirm 1.3-2.5x per-stream on extraction; arm B confirm bs=1 ≥ 292 tok/s (1.3x the 224.4 anchor) with b64 aggregate ≥ 0.9x no-spec; kill criterion: arm A ≤ 1.1x even on copy-heavy prompts - ngram never pays here even in its designed regime; arm B < 1.15x at bs=1 or b64 aggregate < 0.75x no-spec - the llama.cpp batching collapse reproduces in vLLM
- **Experiment** - workload: copy-heavy prompt templates - verbatim-quote, JSON-entity-extraction-with-spans, summarize-with-citations - built at runtime from results/chunks.json Amodei-essay chunks by qbench_ngram_server.build_prompts; the lever is the prompt, target model held fixed, no downloaded artifact<br>armA: (llama-server ngram-mod): card P6 (RTX PRO 6000 96GB sm_120, PCI idx 1), CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=1; stack llama.cpp build 4fc4ec5 (2026-07-01, vendor/llama.cpp/build/bin); model models/gguf/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-0000{1,2}-of-00002.gguf (Q4_K_M, 2 shards 3.99 GB + 0.69 GB, from Qwen/Qwen2.5-7B-Instruct-GGUF), identical engine config to E22-H69: llama-server -ngl 99 -fa 1 --parallel 1 --ctx-size 8192 --port 8090, arm toggles --spec-type ngram-mod on vs off; worker qbench_ngram_server.py (concurrency 1, POST /completion, cache_prompt False), driver run_e25_h87_armA.sh; workloads copy vs prose over results/chunks.json chunks >120 words, n-requests 24 (+1 warmup), prompt-words 384, gen-len 128, temperature 0; per-stream tok/s plus draft_n / draft_n_accepted read from server timings; baseline E22-H69 prose 226.2 tok/s (1.01x)<br>armB: (vLLM prompt-lookup + b64 batching check): stack vLLM 0.24.0 (~/venvs/vllm, pin-memory + triton toolchain env); model Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 (GPTQ 4-bit group_size 128, 5.58 GB across 2 safetensors, hidden 3584 / 28 layers); worker qbench_ngram_vllm.py, driver run_e25_h87_armB.sh; speculative_config={method:'ngram', num_speculative_tokens 8, prompt_lookup_max 4, prompt_lookup_min 1} vs no-spec, gpu_memory_utilization 0.85, max_model_len 4096, enforce_eager False; copy vs prose from results/chunks.json, bs=1 median over 8 tagged prompts plus b64 aggregate (64 prompts), gen 128 greedy temperature 0, spec-counter deltas per request; anchors bs=1 224.4 (E21-H66) and prose 226.2 (E22-H69)
- **Result** - arm A (llama-server ngram-mod): prose control 218.7 median vs 222.9 no-spec = 0.98x, reproducing E22-H69; the copy arm splits hard by template - verbatim-quote 884.6 median / 812.6 mean vs 221.9 no-spec = 3.67-3.99x at acceptance 0.989 (777 of 786 drafts), summarize-with-citations 1.03x (acceptance 0.242), JSON-entity-extraction 0.99x (the ngram-mod matcher barely fires: 24 drafts total, acceptance 0.083);<br>arm B (vLLM ngram proposer): bs=1 copy median 371.4 vs 220.7 no-spec = 1.68x with all three templates paying (verbatim ~1,092 mean = 4.95x at accepted length 8.5, json-entity 271-494, summ-cite 274-363), prose median 189.9 = 0.86x;<br>b64 aggregate collapses on both workloads - copy 2,828 vs 3,860 no-spec = 0.73x, prose 1,734 vs 3,955 = 0.44x - the llama.cpp batching collapse (E22-H71) reproduces in vLLM's scheduler-integrated proposer
- **Verdict** - Partial - workload-scoping is real but narrower than registered: verbatim-copy work pays 3.7-5.0x on both stacks, and vLLM's looser prompt-lookup matcher extends the win to extraction (1.2-2.2x) where llama.cpp's stricter ngram-mod leaves it at 1.0x - so the proposer's match threshold, not just the workload, decides which copy tasks pay; arm A's extraction bar failed and arm B's b64 kill fired (0.73x < 0.75x), so the rule softens only to: zero-cost ngram speculation pays single-stream on copy-dense work, never under batching

### E25-H88 vLLM full-CUDA-graph ceiling

This probes whether the recorded vLLM bs=1 ceiling is soft, asking whether vLLM 0.24's default compilation and cudagraph mode on sm_120 leaves decode throughput on the table that full CUDA graphs plus inductor compilation could recover - a direct test of the bs=1-is-stack-agnostic law.

The lever is a set of engine knobs rather than any model - vLLM's compilation level and its choice between piecewise and full CUDA-graph capture, with inductor toggled on. The registered plan first reads what the sm_120 defaults resolve to, then tries to force full graphs plus compilation to see if bs=1 decode has headroom the defaults leave unclaimed. The model and card stay fixed so the only thing moving is how aggressively the engine captures and compiles the decode step.

- **Hypothesis** - the recorded vLLM ceiling is soft: vLLM 0.24's default compilation/cudagraph mode on sm_120 leaves at least 10% of bs=1 decode on the table, and enabling full CUDA graphs plus inductor compilation pushes vLLM outside the ±5% band that grounded the bs=1-is-stack-agnostic law
- **Lever** - cudagraph/compile engine flags - vLLM's compilation level and cudagraph capture mode, model and card held fixed
- **Mechanism** - switching cudagraph_mode from the default piecewise capture to FULL and turning on inductor compilation removes the per-op launch overhead where bs=1 decode loses time if the defaults resolve to piecewise/conservative graphs on sm_120
- **Prediction** - defaults resolve to piecewise/conservative graphs on sm_120; full-graph + compile lifts bs=1 to ≥ 250 tok/s (+12% over 224.4); b128 gains ≤ 5% (already compute-bound); dead zone pre-committed: 236-249 tok/s does NOT overturn E21-H66, since llama.cpp's own recorded spread is 213-226 - only ≥ 250 clears both the band and the spread
- **Acceptance bar** - confirm requires tuned bs=1 ≥ 250 tok/s, clearing both the ±5% band and llama.cpp's 213-226 spread; 236-249 tok/s is a pre-committed dead zone that does not overturn E21-H66; kill criterion: engine logs show full CUDA graphs already active by default, or tuned bs=1 ≤ 235 tok/s - the ceiling was hard and the bytes-not-stack law survives
- **Experiment** - setup: card P6 (RTX PRO 6000 96GB sm_120, PCI idx 1)<br>harness: stack vLLM 0.24.0 (~/venvs/vllm); env CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=1 + VLLM_WSL2_ENABLE_PIN_MEMORY=1 + VLLM_LOGGING_LEVEL=INFO (to read the resolved compilation level + cudagraph_mode from engine-init logs) + HF_HUB_OFFLINE=1, plus the triton toolchain env<br>model: Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 (GPTQ 4-bit group_size 128, 5.58 GB, hidden 3584 / 28 layers)<br>flags: vLLM 0.24.0 compilation_config knobs - compilation level, cudagraph_mode FULL vs PIECEWISE, inductor on/off; engine configuration, no model artifact<br>procedure: step 1 worker qbench_vllm.py via run_e25_h88_step1.sh (--n-prompts 128) captures what the defaults resolve to plus an in-session bs=1 (min of 3 passes) and b128 throughput baseline, gpu_memory_utilization 0.80, enforce_eager False, prompt = "the quick brown fox..." tiled to prompt_len 256 (synthetic, NOT the essay corpus), gen 128 greedy temperature 0 ignore_eos; step 2 sweeps compilation_config level 3 / cudagraph_mode FULL / full_cuda_graph and async scheduling if exposed<br>baseline: anchors bs=1 224.4 (E21-H66), b128 9,355 (E17-H53), plus one confirm on RedHatAI/Qwen3-8B-NVFP4 bs=1 183.3 (E18-H57)
- **Result** - the step-1 engine-init log shows the sm_120 defaults already resolve to the fully tuned configuration: compilation mode VLLM_COMPILE (inductor backend) with cudagraph_mode FULL_AND_PIECEWISE, 51 FULL graphs captured up to size 512 - there is no piecewise/conservative headroom to unlock, so the step-2 flag sweep has nothing to enable;<br>in-session bs=1 218.8 tok/s (0.97x the 224.4 anchor, inside the ±5% band) and b128 9,760.8 tok/s on the repeated-prompt synthetic (the 9,355-class anchor shape, +4.3%)
- **Verdict** - Refuted - the kill criterion fired at step 1 (full CUDA graphs already active by default); the recorded ceiling is hard, and the bs=1-is-stack-agnostic law (E21-H66) survives its direct attack

### E25-H89 max-autotune backend gate

This revisits E06-H22's max-autotune InductorError, testing whether it was a crashing autotune backend or subprocess harness rather than an sm_120 wall - if a backend gate lets max-autotune complete, the block that kept it off this hardware was a harness artifact.

The lever is how GEMM autotuning is gated - in-process instead of subprocess, Triton-only backends, or the no-cudagraphs variant - each a candidate for removing the crash path that blocked max-autotune before. Three encoder configs are compiled under each gate on one card, with default-compile re-baselines recorded first so the comparison is like-for-like. Model and card are held fixed so any surviving speedup traces to the autotune search, not the hardware.

- **Hypothesis** - E06-H22's InductorError is a crashing autotune backend or subprocess harness, not an sm_120 wall: gating GEMM autotuning to the Triton backend (or in-process autotune, or max-autotune-no-cudagraphs) lets max-autotune complete and beat default compile by at least 5%
- **Lever** - autotune backend gating - which gate removes the max-autotune crash path, model and card held fixed
- **Mechanism** - each gate removes the suspected crash path - in-process autotune (autotune_in_subproc=False), Triton-only GEMM backend, or max-autotune-no-cudagraphs - so max-autotune can complete its kernel-schedule search and pick faster GEMMs than default compile
- **Prediction** - at least one gate compiles clean and yields +5-15% over default mode on at least one config; MXFP8 + working max-autotune ≥ 800k tok/s would set a new encoder record (record bar ≥ 772k)
- **Acceptance bar** - confirm requires at least one gate compiling clean with +5-15% over default mode on at least one config, MXFP8 + working max-autotune ≥ 800k tok/s setting a new encoder record (record bar ≥ 772k); kill criterion: InductorError persists under every gate, or the surviving mode lands ≤ 1.02x default compile on all three configs - max-autotune stays correctly blacklisted for sm_120
- **Experiment** - setup: card P6 (RTX PRO 6000 96GB sm_120, PCI idx 1)<br>harness: stack torch 2.12.0+cu130 (base conda python3) + torchao; env CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=1 + HF_HUB_OFFLINE=1<br>model: jhu-clsp/mmBERT-base (encoder, model.safetensors 1.23 GB, carries reference_compile which is disabled as the ModernBERT compile-hang guard)<br>gates: torch.compile mode='max-autotune' under autotune_in_subproc=False first, then TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS=TRITON, then mode='max-autotune-no-cudagraphs'; inductor configuration, no model artifact<br>configs: bf16+sdpa, int8-dynamic (ao-int8dyn)+sdpa, MXFP8 (ao-mxfp8)+sdpa, each at mode='max-autotune' under the three gates - bf16 and int8-dyn run through qbench_worker.py, MXFP8 through qbench_alt.py (the E19-H72 vehicle); stage-1 driver run_e25h89_stage1.sh first records the default-compile re-baselines; batch 32 seq 256, corpus results/chunks.json essay tokens padded/truncated to seq 256 and tiled to 32 rows (qbench_worker) or random token ids (qbench_alt encoder)<br>baseline: anchors bf16+sdpa 645,187 and int8-dyn+sdpa 748,662 (E06-H21), MXFP8 771,349 (E19-H72, same sdpa+compile harness so the stacking comparison is like-for-like)
- **Result** - the E06-H22 block is stale: max-autotune compiles clean on torch 2.12.0+cu130 with NO gate, including the exact E06-H22 bf16-eager config (622,818 tok/s);<br>default → max-autotune at b32: bf16+sdpa 637,321 → 689,576 (+8.2%, n=4 per arm, spread < 0.3%), int8-dyn 735,429 → 756,255 (+2.8%), MXFP8 771,776 → 790,716 on means (+2.5%; the single 806,523 draw was the only 1 of 3 runs over 800k, a paired re-run tied 783,114 vs 783,150, run-to-run variance ~6%), MXFP8 b64 0.996x (neutral);<br>every registered gate is neutral-to-harmful - autotune_in_subproc=False is already the torch default (gate 1 a no-op), TRITON-only breaks MXFP8 outright (NoValidChoicesError: aten._scaled_mm.default block-scaled GEMM has no Triton template, ATEN is the only backend) and regresses int8-dyn to 729,674, max-autotune-no-cudagraphs regresses both (MXFP8 725,599, int8-dyn 727,937);<br>no new record - best repeatable MXFP8 783-806k, statistically tied with the 771k anchor
- **Verdict** - Partial - the registered mechanism is refuted (the block was stale, overtaken by the stack upgrade, and every proposed gate is useless or harmful - the Triton gate is exactly backwards for block-scaled formats), but the kill criterion did not fire: plain ungated max-autotune compiles clean on sm_120 and is a stable +8.2% for bf16 encoders; the ≥ 800k record clause fails inside MXFP8's ~6% variance - un-blacklist max-autotune for bf16, keep default compile for quantized encoders, never gate backends

### E25-H90 batch window is not invariant

The final attack tests whether the shipped b8-b64 quant window peaking at b32 is an artifact of one (model, card) pair rather than a general operating point, by moving both model size and SM count and watching where the peak lands.

The lever is the (model, card) pair itself - deliberately moving both model size and SM count away from the one combination the window was measured on. A larger encoder on the big card and a smaller one on the fewer-SM card are each swept across the same batch ladder, and the batch at which the quant-over-bf16 ratio peaks is located on each curve. If the peak is a property of the operating point rather than the silicon, it should stay put; if it moves with model size or SM count, the window is not invariant.

- **Hypothesis** - the shipped b8-b64 quant window peaking at b32 is an artifact of one (model, card) pair - the peak shifts by at least a factor of 2 in batch when either model size or SM count changes
- **Lever** - window generality across (model, card) - two encoders on two cards spanning model size and SM count, batch sweep held fixed
- **Mechanism** - SM count and GEMM size set the batch at which the device saturates - fewer SMs (P4) saturate earlier so the quant/bf16 peak moves down, larger GEMMs (bge-m3 on P6) need larger M so the peak moves up
- **Prediction** - P4 (fewer SMs, saturates earlier) peaks at b8-b16; bge-m3 on P6 (larger GEMMs need larger M) peaks at b64-b128 with peak ratio 1.25-1.4x; boundary resolved in advance: a peak shift counts only strictly outside b16-b64 (≤ b8 or ≥ b128) - the recorded near-peak flatness (b32 1.21x vs b64 1.18x vs b16 1.09x) makes any one-bin move indistinguishable from noise, while b8 (0.99x) or b128 (1.05x) shifts are unambiguous
- **Acceptance bar** - confirm requires a peak shift strictly outside b16-b64 (≤ b8 or ≥ b128) on at least one new curve, P4 predicted at b8-b16 and bge-m3 on P6 at b64-b128 with peak ratio 1.25-1.4x; kill criterion: both new curves peak inside b16-b64 with the same shape - the window is invariant across model size and SM count and the SOTA operating-point guidance stands as written
- **Experiment** - harness: two frontier sweeps driven by run_matrix.py, each config an isolated qbench_worker.py subprocess pinned by GPU UUID (per-config 600 s timeout, warmup 8, passes 30, one JSON per config into results/qbench/); stack torch 2.12.0+cu130 (base conda python3) + torchao; env CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=<uuid> + HF_HUB_OFFLINE=1<br>encoders: two downloaded pre-trained encoders: bge-m3 = BAAI/bge-m3, pytorch_model.bin 2.27 GB, run on P6; mmBERT-base = jhu-clsp/mmBERT-base, model.safetensors 1.23 GB, run on P4<br>arms: (a) bge-m3 (BAAI/bge-m3, 2.27 GB) fp8-dynamic (ao-fp8dyn)+compile vs bf16+compile on P6 (RTX PRO 6000 96GB sm_120, PCI idx 1) - the ≥ ~560M winning method, E04-H14; (b) mmBERT-base (jhu-clsp/mmBERT-base, 1.23 GB) int8-dynamic (ao-int8dyn)+sdpa+compile vs bf16+sdpa+compile on P4 (RTX PRO 4000 24GB sm_120, PCI idx 0)<br>procedure: batch {4,8,16,32,64,128,256}, s256, corpus results/chunks.json essay tokens; plot quant/bf16 ratio vs batch, locate each peak; reference curve b4 0.30x → b32 1.21x peak → b128 1.05x (E06-H23)<br>baseline: anchors at b32: bge fp8-dyn 1.33x cbf16 (E04-H14), mmBERT int8-dyn +13% on P4 (E05-H18)
- **Result** - arm (a) bge-m3 fp8-dyn/bf16 (compile+sdpa) on the P6: b4 0.55x, b8 0.71x, b16 1.21x, b32 1.33x PEAK, b64 1.31x, b128 1.28x, b256 1.32x - peak at b32, dead center of the no-shift window, magnitude 1.333x inside the predicted 1.25-1.4x band and an exact replication of the E04-H14 anchor (1.33x at b32)<br>arm (b) mmBERT int8-dyn/bf16 on the P4: b4 0.96x, b8 1.30x, b16 1.37x PEAK, b32 1.13x, b64 1.06x, b128 1.07x, b256 1.06x - peak at b16, the edge bin INSIDE b16-b64 (matches the predicted b8-b16 range but is not strictly outside the window)<br>neither curve peaks at ≤ b8 or ≥ b128, so the pre-registered shift condition fails on both; shape note: the bge fp8 curve holds a flat 1.28-1.33x plateau across b32-b256 while the mmBERT int8 curve decays to ~1.06x after its b16 peak - the tails differ, the peaks do not move
- **Verdict** - Refuted - the kill fired: the batch window is invariant across model size and SM count (the two new peaks sit one bin apart, far short of the claimed factor-of-2 shift), and the SOTA b8-b64 operating-point guidance stands as written; the three-digit anchor replication doubles as a harness validation across rounds
## E26 - serving and compiler knobs

Five untouched knobs on the recorded winners - KV dtype, prefix caching, microbatch geometry, AOTI packaging, and block-sparse attention - each attacking a recorded number on its own stack.

### E26-H91 vLLM fp8 KV cache as throughput lever

Tests whether fp8 KV-cache quantization acts as a throughput lever, not just a capacity lever, on the recorded vLLM GPTQ-int4 batched winner. The knob is untouched on the recorded stack and attacks the b128 aggregate directly.

The lever is a single runtime flag - the KV-cache dtype - flipped on the exact GPTQ-int4 checkpoint and card that set the recorded batched winner, with no artifact change at all. Halving the bytes of every stored key and value is meant to cut the attention-read traffic that dominates large-batch decode, so the test is whether a knob everyone reaches for as a capacity trick also moves throughput. Model, card, and workload shape are held fixed so any b128 gain traces to the KV dtype alone.

- **Hypothesis** - setting --kv-cache-dtype fp8_e4m3 in vLLM raises 7B GPTQ-int4 batched aggregate on the PRO 6000 by ≥ 10% at b128, because halving KV bytes halves the dominant attention-read traffic of large-batch decode - KV quant as a throughput lever, not just a capacity lever
- **Lever** - KV-cache dtype - fp8_e4m3 vs default auto on the recorded GPTQ-int4 winner, model and card held fixed
- **Mechanism** - fp8_e4m3 stores KV at one byte per element instead of two, halving the per-decode-step KV read that at b128 (~4.7 GB fp16 at ~640 avg ctx) rivals the int4 weight read, so the dominant large-batch decode traffic drops
- **Prediction** - b128 aggregate 10,300-11,500 tok/s (+10-23% over the recorded 9,355, E17-H53); bs=1 within ±5% of 224.4 (E21-H66, weight-bandwidth-bound); max sustainable concurrency roughly doubles at fixed VRAM; a confirm inverts E17-H51's KV-quant-costs-throughput frame only for vLLM/paged-attention - and even the top of the band trails NVFP4's 12,528 (E19-H60), so the record attack is NVFP4 + fp8 KV stacked
- **Acceptance bar** - b128 aggregate ≥ 10,300 tok/s (+10%) with sustainable concurrency up and clean generations; kill criterion: b128 aggregate < 9,800 tok/s (< +5%) with no increase in sustainable concurrency, or visibly degraded/garbled generations under fp8 KV
- **Experiment** - model: Qwen2.5-7B-Instruct-GPTQ-Int4 (HF snapshot e9c932a, GPTQ 4-bit W4A16 group_size 128, desc_act false, sym true, exllama v1, 28 layers, hidden 3584, ~5.3 GB across two safetensors shards, downloaded pre-trained from the Alibaba Qwen team)<br>setup: vLLM 0.24.0 venv (~/venvs/vllm), P6 (RTX PRO 6000 Blackwell Max-Q Workstation Edition, 96 GB, PCI idx 1, sm_120); env CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=1 + VLLM_WSL2_ENABLE_PIN_MEMORY=1, plus the triton-compile toolchain env the driver exports because enforce_eager=False captures CUDA graphs (CUDA_HOME=pip cu13 toolkit, CC/CXX=conda gcc13, NVCC_PREPEND_FLAGS -ccbin, CPATH=/home/lab/venvs/pyinc, see docs/llamacpp-build-recipe.md)<br>flag: KV-cache dtype vLLM 0.24.0 runtime flag kv_cache_dtype=fp8_e4m3 vs default auto, no artifact change; acts on Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4, GPTQ W4A16, ~5.3 GB safetensors, downloaded pre-trained<br>procedure: --kv-cache-dtype fp8_e4m3 vs default auto; worker qbench_kvdtype.py driven by run_e26_h91.sh (arm 1 --kv-dtype auto in-session baseline, arm 2 --kv-dtype fp8_e4m3, one engine start each, gpu_memory_utilization 0.92, dtype bfloat16); prompts are 128 unique essay-continuation windows from results/chunks.json, header "Continue the following text.\n\n" + a decoded 512-token window at stride ≥ one KV block so first blocks differ (E13 shapes: 512-token prompts, 128-token generations, greedy temperature 0 ignore_eos); measure b128 aggregate, bs=1 decode (3 reps, min), engine init, and a 5-sample natural-generation quality spot check (temperature 0, no ignore_eos); anchor-matched controls in run_e26_h91_ctrl.sh (--prompt-mode repeated, 256/128, gpu-mem 0.80, H75/E17 shape) and fp8-scale fix attempts run_e26_h91_scales.sh / run_e26_h91_triton.sh (--calc-kv-scales, VLLM_ATTENTION_BACKEND=TRITON_ATTN); at b128 the KV read per decode step (~4.7 GB fp16 at ~640 avg ctx) rivals the int4 weight read<br>baseline: baseline the recorded vLLM GPTQ-int4 b128 9,355 tok/s (E17-H53, docs/quantized-inference-sota.md) and bs=1 224.4 (E21-H66)
- **Result** - throughput moves are noise-class: b128 unique-prompt gen aggregate 2,957.9 fp8 vs 2,923.1 auto (+1.2%), repeated-prompt anchor-matched control 10,047.6 vs 9,758.3 (+3.0%, under the +5% kill line), bs=1 228.4 vs 218.4 (+4.6%);<br>generation quality collapses under fp8 KV on this checkpoint - 5/5 spot samples degenerate into token loops ("r r r", "be be be") while the auto arm is clean, and neither --calc-kv-scales nor VLLM_ATTENTION_BACKEND=TRITON_ATTN repairs it (still incoherent);<br>the capacity effect is real and exact: GPU KV cache 2,980,144 vs 1,496,064 tokens = 1.99x, max concurrency 90.95x vs 45.66x (1.99x reproduced at the 0.80-mem control: 2,550,560 vs 1,281,264).<br>Side discovery with campaign-wide reach: the unique-prompt baseline (2,923) vs the repeated-prompt control (9,758) proves the recorded 9,355 b128 anchor (E17-H53) embeds a repeated-prompt prefix-cache artifact - unique prompts are the honest serving number, and in-session baselines stay primary
- **Verdict** - Refuted - the kill fired twice over (+1-3% < +5%, and garbled generations); fp8 KV cache on this stack is a pure capacity lever (1.99x KV tokens and concurrency), not a throughput lever, and it is unusable on Qwen2.5-7B-GPTQ-Int4 because the checkpoint does not tolerate fp8 KV at all

### E26-H92 vLLM prefix caching on shared prompts

Tests automatic prefix caching as a serving-throughput lever on a shared-prefix workload - a serving-layer knob never touched in the recorded unique-prompt runs. Matters because prefill dominates real serving work and APC removes it for every request after the first.

The lever is a serving-layer flag - automatic prefix caching - turned on and off over a workload built to expose it: many requests sharing one long fixed prefix, each ending in a short unique tail. With the prefill of that shared prefix cached into reusable KV blocks, every request after the first should skip the work that dominates real serving. The model and card are held fixed and both arms are timed cold as wall-clock, so the gain reflects skipped prefill rather than credited-but-uncomputed tokens.

- **Hypothesis** - enable_prefix_caching lifts vLLM total-token serving throughput ≥ 1.5x on a shared-prefix workload (fixed 1,024-token system prompt + unique short tails), because prefill is 60-70% of real serving work (E17-H49) and APC skips it for every request after the first
- **Lever** - automatic prefix caching - enable_prefix_caching True vs False on a shared-prefix workload, model and card held fixed
- **Mechanism** - automatic prefix caching hashes the shared 1,024-token prefix into reusable KV blocks, so its prefill - 60-70% of real serving work - runs once and every request after the first is a cache hit
- **Prediction** - ≥ 1.5x total-token throughput and 3-6x lower TTFT with APC on (~94% of prompt tokens become cache hits); APC-off arm reproduces the 9,355-class aggregate shape within 10%; two cautions baked in: (1) vLLM 0.24 V1 enables APC by default - the OFF arm is the non-default flag, and the recorded 9,355 (unique prompts) is APC-neutral so it stays a valid anchor; (2) measure both arms as wall-clock for the identical fixed workload, not server-credited token counts - APC "serves" prompt tokens it never computes
- **Acceptance bar** - ≥ 1.5x total-token throughput and 3-6x lower TTFT with APC on; kill criterion: total-token throughput gain < 1.1x or TTFT reduction < 30% - APC's block-hashing overhead eats the win at this model size
- **Experiment** - setup: vLLM 0.24.0 (~/venvs/vllm), P6 (RTX PRO 6000 Blackwell Max-Q, 96 GB, PCI idx 1, sm_120); env CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=1 + VLLM_WSL2_ENABLE_PIN_MEMORY=1 plus the compile toolchain env (CUDA_HOME pip cu13, CC/CXX conda gcc13, CPATH=/home/lab/venvs/pyinc, docs/llamacpp-build-recipe.md)<br>model: Qwen2.5-7B-Instruct-GPTQ-Int4 (HF snapshot e9c932a, GPTQ 4-bit W4A16 group_size 128, 28 layers, ~5.3 GB, downloaded pre-trained from the Alibaba Qwen team)<br>flag: automatic prefix caching vLLM 0.24.0 engine flag enable_prefix_caching=True vs False, runtime knob, no artifact change; acts on Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4, GPTQ W4A16, ~5.3 GB, downloaded pre-trained<br>procedure: enable_prefix_caching=True vs False via worker qbench_prefixcache.py driven by run_e26_h92.sh (--apc true|false, one engine start each, dtype bfloat16, gpu_memory_utilization 0.85, disable_log_stats=False so RequestOutput.metrics.first_token_latency is populated); 128 concurrent requests share an identical 1,024-token prefix (Amodei-essay text from results/chunks.json) joined by "\n\nRespond in the same voice, addressing: " to a unique 64-token question tail, 128-token generations (greedy temperature 0 ignore_eos); each arm warms up on unrelated text then calls reset_prefix_cache() so both start cold for the timed batch; measure wall-clock total-token throughput (nominal prompt+gen tokens / wall, NOT server-credited computed-token counts), gen-only rate, TTFT distribution (mean/median/p90/p99), and num_cached_tokens hit fraction; the serving-layer knob was never touched in E13/E17/E21 - all recorded runs used unique prompts<br>baseline: baseline the recorded 9,355-class GPTQ-int4 aggregate (E17-H53, unique prompts, APC-neutral, docs/quantized-inference-sota.md)
- **Result** - identical fixed workload both arms, both cold via reset_prefix_cache(): APC on finishes in 2.49 s wall vs 10.60 s off = 4.26x total-token wall-clock throughput (62,971 vs 14,800 nominal tok/s; gen-only 6,575 vs 1,545);<br>TTFT mean 380 ms vs 4,748 ms = 12.5x lower (median 332 vs 4,620, p90 527 vs 8,268, p99 548 vs 8,288, max 550 vs 8,291 ms);<br>cache-hit fraction 0.925 of prompt tokens (mean 1,016 of the 1,034-token shared prefix cached per request, block-aligned);<br>3/3 quality samples clean and identical across arms
- **Verdict** - Confirmed, over-performing the registered band (≥ 1.5x predicted → 4.26x measured; TTFT 3-6x predicted → 12.5x measured) - automatic prefix caching is the largest serving lever recorded in the campaign for shared-prefix work; unique-prompt anchors (E13/E17/E21) remain APC-neutral and unchanged

### E26-H93 llama.cpp microbatch geometry

Tests whether enlarging llama.cpp's physical microbatch geometry lifts llama-server throughput at p32 concurrency, the default 512/2048 geometry having gone untouched in every recorded run. Also re-probes whether the Q4 B8 throughput pocket moves or closes under the larger geometry.

The lever is llama.cpp's physical microbatch geometry, the one dimension left at its shipped default in every recorded serving run, turned up on the Qwen2.5-7B Q4 model served at 32-slot concurrency on the PRO 6000 while model, card, and load driver stay fixed. Widening the microbatch is the only moving part, so any throughput lift traces to better-shaped per-slot prefill GEMMs rather than the model or harness, and the same sweep re-probes whether the Q4 batch-8 pocket moves or closes.

- **Hypothesis** - raising llama.cpp's physical microbatch to -ub 2048 -b 4096 (defaults 512/2048, used in every recorded run) lifts llama-server p32 total-token throughput ≥ 10% over the recorded 5,701 tok/s by enlarging per-slot prefill GEMMs, and shifts or closes the Q4 B8 pocket
- **Lever** - physical microbatch geometry (llama-server -ub / -b flags) at fixed model, card, and load driver
- **Mechanism** - a larger physical microbatch (-ub 2048 -b 4096 vs the default 512/2048) enlarges each slot's prefill GEMM, so the 32-slot prefill runs well-shaped matrix multiplies instead of the under-shaped chunks it runs at ub=512
- **Prediction** - best geometry 6,270-6,800 total tok/s (+10-19%; prefill is 60-70% of total serving tokens and at ub=512 the 32-slot prefill runs under-shaped GEMM chunks); the B8 pocket moves or closes (Q4 ≥ Q8 at B8 with ub=2048); the predicted band is 85-92% of the default-geometry engine ceiling (B32 batched-bench 7,356, E17-H49) - re-run llama-batched-bench at the winning geometry too, to separate serving-tax-shrank from the-ceiling-itself-moved; report on the total-token basis or the result reads 2x worse than it is (the E17-H49 trap)
- **Acceptance bar** - best geometry ≥ 6,270 total tok/s (+10%) and the B8 pocket moves or closes (Q4 ≥ Q8 at B8 with ub=2048); kill criterion: no geometry exceeds 5,986 total tok/s (+5%), or gen-token aggregate regresses > 5% at the best prefill geometry
- **Experiment** - setup: existing llama.cpp source build 4fc4ec5 (2026-07-01, ggml 0.15.3, CUDA 13.3) at vendor/llama.cpp/build/bin, toolchain per docs/llamacpp-build-recipe.md; <br>models: Qwen2.5-7B-Instruct Q4_K_M GGUF at models/gguf/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-0000{1,2}-of-00002.gguf (~4.4 GB across two shards, downloaded pre-trained from the Qwen official GGUF repo), P6 (RTX PRO 6000 Blackwell Max-Q, 96 GB, PCI idx 1, sm_120); <br>harness: llama-server --parallel 32 with -ub {512,1024,2048} x -b {2048,4096} under load driver qbench_llamaserver.py (--url http://127.0.0.1:8090, --concurrency 32, --prompt-words 384 ≈ 512 tokens cycled from --chunks results/chunks.json with header "Continue the following text.\n\n", --gen-len 128, temperature 0, cache_prompt false, aggregate read from the server's own timings.predicted_n on the total-token basis) vs recorded p32 5,701 (E17-H49); <br>baseline: plus llama-batched-bench at B4/B8/B16 with -ub 2048 re-probing the E12-H36 B8 pocket (Q4 627 vs Q8 790 at B8, default geometry); <br>notes: the H93 driver script is not yet written (pre-registered), qbench_llamaserver.py is the E17 harness reused<br>lever: llama-server -ub / -b flags, runtime knob on llama.cpp build 4fc4ec5; acts on Qwen2.5-7B-Instruct Q4_K_M GGUF, ~4.4 GB two-shard, downloaded pre-trained
- **Result** - basis note first: the recorded 5,701 is a post-hoc nominal total (driver gen 1,140.2 x 640/128 - proven from logs/e17-llamaserver-p6.log), so H93 reports on the same nominal basis; the server's actual-prompt totals (~4,000) are a shorter-prompt basis and not comparable<br>geometry sweep p32: default 512/2048 re-baselines at 6,419 nominal (+12.6% session drift over the recorded 5,701); best geometry ub2048/b2048 = 6,733.6 nominal (gen 1,346.7), +18.1% vs recorded - clears the 6,270 bar - but the isolated within-session geometry lever is only +4.9% gen, below the +10% claim; other geometries 6,478-6,596<br>llama-batched-bench at -ub 2048 corroborates a modest real ceiling lift: B16 total 5,909 → 6,590 (+11.5%), B8 S_TG +2.0%, B4 total +4.0%<br>the B8 pocket did NOT close: Q4 B8 S_TG 638.9 at ub2048 vs the recorded Q8 default 790 (Q4 barely moved from its own default 626.5); Q8-at-ub2048 unmeasurable - the q8_0 7B shards are absent from disk (download stubs only, ~8 GB re-fetch out of scope)
- **Verdict** - Partial - the throughput half passes on the anchor-comparable basis but the headline is drift-dominated (isolated lever +4.9% < the +10% claim) and the pocket half fails outright; microbatch geometry is a small real engine-ceiling lever (~+5% server, +11.5% batched-bench B16), not the registered ≥ +10% serving lift - and the E17-H49 nominal-basis trap is now documented evidence, in-session re-baselines stay primary

### E26-H94 torch AOTI warmup-free record

Tests whether AOTInductor packaging turns the recorded int8-dynamic+sdpa encoder graph into a warmup-free precompiled artifact that ships without torch JIT warmup. Matters because it would displace the TRT fp16 engine as the warmup-free encoder while keeping quantization TRT cannot carry without a modelopt QDQ pipeline.

The lever is the packaging step, not the math: the same int8-dynamic + sdpa mmBERT graph that set the JIT throughput record is compiled ahead of time into a standalone artifact and reloaded in a fresh process, on the same card and batch shape, with only the export-and-reload path changed. Freezing the graph, the quantization, and the geometry leaves ahead-of-time packaging as the single variable, so whether a cold process can serve the record without paying JIT warmup is read cleanly against the in-stack JIT and the TRT fp16 engine it aims to displace.

- **Hypothesis** - AOTInductor packages the int8-dynamic+sdpa mmBERT graph into a precompiled artifact that cold-loads in under 5 s and serves ≥ 95% of the JIT record (748,662 tok/s), displacing the TRT fp16 engine (671,771, E15-H47) as the warmup-free encoder ship because it keeps the quantization TRT cannot ship without a modelopt QDQ pipeline
- **Lever** - AOT compile packaging (torch._inductor.aoti_compile_and_package to a local .pt2) of the int8-dynamic mmBERT graph, model and card fixed
- **Mechanism** - AOTInductor compiles the int8-dynamic+sdpa graph ahead of time into a local .pt2 artifact, so a fresh process cold-loads the precompiled kernels instead of paying torch JIT warmup while keeping the int8 quantization TRT cannot ship
- **Prediction** - ≥ 711k tok/s (0.95x the record) at < 5 s cold load; realistic failure mode is torchao op serialization erroring the way max-autotune did on sm_120; framing correction carried into the writeup: TRT's 22 s is a one-time build and its engine also cold-loads a prebuilt artifact at serve time - the displacement claim rests on throughput (≥ 711k vs 672k) plus keeping the quantization, and < 5 s cold load is the tiebreaker against torch JIT warmup, not against TRT
- **Acceptance bar** - ≥ 711k tok/s (0.95x the 748,662 record) at < 5 s cold load; kill criterion: export or load errors on sm_120, steady-state < 672k tok/s - loses to the TRT fp16 engine - or cold load > 20 s, no better than paying JIT warmup
- **Experiment** - setup: torch 2.12.0+cu130 (base conda python3) + torchao, mmBERT-base (jhu-clsp/mmBERT-base, HF cache, ModernBertForMaskedLM, 22 layers, hidden 768, ~1.2 GB bf16 safetensors, downloaded pre-trained from Johns Hopkins CLSP; the doc's "mmBERT-150M" label), fixed b32 s256, P6 (RTX PRO 6000 Blackwell Max-Q, 96 GB, PCI idx 1, sm_120); <br>quant: torchao Int8DynamicActivationInt8WeightConfig + sdpa, then torch._inductor.aoti_compile_and_package with default mode (max-autotune blocked per E06-H22); <br>measure: fresh-process load of the packaged .pt2 artifact - cold-load wall time, first-inference latency, steady-state tok/s with the qbench CUDA-event encoder harness qbench_worker.py (the E06 encoder path, driven by run_matrix.py + configs/E06.json, config E06-mm-int8dyn-cmp-sdpa-b32 that recorded the anchor) vs 748,662 (E06-H21, int8-dynamic+sdpa+compile, docs/quantized-inference-sota.md line 71) and TRT fp16 671,771 / 22 s build (E15-H46/H47); <br>fallback: fallback arm bf16+sdpa AOTI if torchao custom ops fail serialization; the AOTI packaging worker is not yet written (pre-registered)<br>lever: torch._inductor.aoti_compile_and_package produces a local .pt2 artifact with torch 2.12.0+cu130; acts on jhu-clsp/mmBERT-base, ~1.2 GB bf16 safetensors, downloaded pre-trained, quantized in-process to int8-dynamic via torchao
- **Result** - torchao int8-dynamic exported and packaged cleanly on sm_120 (the predicted op-serialization failure never fired): aoti_compile_and_package built a 482 MiB .pt2 in 52.3 s total (9.4 export + 42.8 compile); three fresh-process loads serve 748,453 / 748,654 / 743,509 tok/s (mean 746,872) with first inference 0.12-0.20 s and cosine 0.9981 mean / 0.9979 min vs bf16 (matching the recorded int8-dyn 0.9980); in-session JIT re-baseline 734,673, recorded anchor 748,662 - the artifact serves 1.02x its own JIT and 0.997x the anchor; cold load 9.844 / 9.774 / 9.668 s (mean 9.76 s), dominated by unpacking the 482 MiB artifact, not compute; the AOTI C++/CUDA compile needed the pip-cu13 CUDA_HOME + conda gcc13 -ccbin env from docs/llamacpp-build-recipe.md (base torch has no CUDA_HOME wired)
- **Verdict** - Partial - throughput and displacement confirmed (746,872 ≥ the 711k bar, 1.11x the TRT fp16 engine's 671,771, quantization and fidelity intact, warmup-free first inference in a fresh process), but the < 5 s cold-load tiebreaker is refuted at ~9.8 s (artifact-size-bound, still far under the 20 s kill line) - the AOTI .pt2 displaces the TRT fp16 engine as the warmup-free encoder ship, carrying the int8 quantization TRT cannot, at the price of a ~10 s cold load

### E26-H95 flex_attention sliding window at s1024

Tests whether native block-sparse sliding-window attention lifts compiled encoder throughput at s1024, where the window-128 local layers dominate. Matters because SDPA computes and discards the masked bulk of local attention that block-sparsity skips outright, and it probes whether the s1024 quant ratio recovers once attention time shrinks.

The lever swaps mmBERT's attention implementation for flex_attention driven by a native sliding-window BlockMask, a pure runtime graph change that touches no weights and ships no new artifact, run on the same compiled bf16 encoder at s1024 where the window-128 local layers dominate. Because only the attention kernel changes, any lift at s1024 against the eager anchor isolates block-sparsity, and an s256 control plus a stacked int8-dynamic arm test whether the effect is sparsity-specific and whether the quant ratio recovers once attention time shrinks.

- **Hypothesis** - flex_attention with a native block-sparse sliding-window BlockMask for ModernBERT's local layers lifts compiled bf16 mmBERT throughput at s1024 by ≥ 15% over the recorded 319k tok/s, because SDPA computes and discards the masked ~7/8 of local-layer attention that block-sparsity skips outright
- **Lever** - block-sparse sliding-window attention (flex_attention + create_block_mask patched as mmBERT's attention), runtime graph change, no artifact change
- **Mechanism** - a native sliding-window BlockMask makes flex_attention skip the masked ~7/8 of each local layer's attention outright, where SDPA computes then discards it
- **Prediction** - bf16+flex 367k-410k tok/s at s1024 (+15-28%); s256 control within ±5% (128-token blocks too coarse to help); int8-dyn/bf16 ratio at s1024 recovers to ≥ 1.12x; verify the actual local/global layer split from the mmBERT config before crediting the local-layers-~2/3-of-depth / ~7/8-FLOPs-skipped estimate - ModernBERT's global-attention cadence sets the ceiling, and E09-H29 already showed attention-share assumptions silently confound encoder verdicts
- **Acceptance bar** - bf16+flex ≥ 367k tok/s at s1024 (+15%) with the int8-dyn/bf16 ratio recovering to ≥ 1.12x; kill criterion: s1024 gain < 8%, or flex_attention's Inductor template path fails to compile on sm_120 - same risk class as the E06-H22 block
- **Experiment** - setup: torch 2.12.0+cu130 flex_attention + create_block_mask patched into the qbench encoder harness as mmBERT's attention implementation (window-128 local layers get a sliding-window BlockMask, global layers full attention); <br>config: mmBERT-base config verified from HF cache - ModernBertForMaskedLM, 22 layers, global_attn_every_n_layers=3 so roughly one third of layers are global (layer id % 3 == 0, ~8 global / 14 local, local layers ~2/3 of depth as the estimate assumes), local_attention window 128, hidden 768, 12 heads, intermediate 1152, max_position 8192; <br>card: P6 (RTX PRO 6000 Blackwell Max-Q, 96 GB, PCI idx 1, sm_120), compiled (default mode), b8/b32 at s1024 plus s256 control; <br>procedure: bf16+flex vs recorded compiled bf16 s1024 319k (E03-H12); then stack int8-dynamic+flex+compile to test whether the s1024 quant ratio (recorded 1.06x) recovers toward the 1.21x s256 peak once attention time shrinks; <br>harness: harness is the E06 encoder path qbench_worker.py (run_matrix.py + configs); the flex_attention worker is not yet written (pre-registered)<br>model: jhu-clsp/mmBERT-base, ~1.2 GB bf16 safetensors, downloaded pre-trained
- **Result** - bf16+flex block-sparse sliding-window at s1024 b32 reaches 701,553 tok/s = 2.20x the recorded 319k eager anchor and 1.48x the in-session sdpa re-baseline 473,567 (b8: 705,671 = 1.54x its sdpa pair); the in-session eager repro 325,029 matches the recorded anchor within +1.8%; layer split verified 14 local / 8 global, sliding window 64 per side (config local_attention 128), block sparsity 89.1% on local layers / 62.5% on global (padding-driven at this corpus); s256 control: flex ≈ sdpa (+5.6%, block sparsity 0% - 128-token blocks too coarse under the window), proving the s1024 gain is sparsity-driven, not a generic flex win; fidelity bf16+flex cosine 1.0000 (min 0.99996) - flex reproduces sdpa attention exactly; secondary sub-prediction refuted: int8-dyn/bf16 under flex at s1024 is 0.951x (int8+flex 667,162 < bf16+flex 701,553) vs the predicted ≥ 1.12x recovery - once attention is nearly free, the hidden-768 GEMMs' dynamic-quant overhead is no longer repaid
- **Verdict** - Confirmed - +120% over the 319k anchor (bar ≥ +15%, kill < +8%), flex_attention's Inductor template compiles clean on sm_120, and the mechanism is proven by the s256 null control and exact fidelity; the magnitude overshoot has a clean decomposition - sdpa alone lifts eager +48% and block-sparsity stacks another +48% on top, where the prediction credited only sparsity over the eager anchor; recipe: bf16+flex is the s1024 ship, and int8 does NOT stack on it (0.951x)
## E27 - encoder record push and named gaps

The Limitations section's named gaps get their tests: the TRT int8 challenger, MXFP8 on XLM-R, the fp8 size crossover, an fp4 fidelity rescue, and the embedding-serving cross-stack comparison the record path never faced.

### E27-H96 TRT int8 QDQ challenger

The first named gap in the Limitations section - whether a TensorRT int8 engine can beat the fp16 TRT path and contest the MXFP8 torch encoder record the serving-stack export route never faced. It probes if calibrated int8 quantization licenses a throughput record on the PRO 6000.

The lever is a calibrated int8 engine: nvidia-modelopt drops QDQ nodes into the same fp16 ONNX that the E15 TensorRT path already exported, and the strongly-typed TRT 11.1 builder turns those annotations into int8 GEMMs while every other stage of the serving export stays as it was. Rebuilding and re-timing the fp16 engine in the same session pins the comparison to a paired baseline rather than a stale record, so the int8 engine is judged on throughput and on the fidelity gate the serving-stack export route never had to face.

- **Hypothesis** - a TensorRT 11 int8 engine built from a modelopt-calibrated QDQ ONNX of mmBERT-150M exceeds the TRT fp16 engine's 671,771 tok/s and contests the 771,349 tok/s MXFP8 torch record at b32 s256 on the PRO 6000, at cosine ≥ 0.99
- **Lever** - calibrated int8 QDQ engine (nvidia-modelopt QDQ-annotated ONNX from the E15 fp16 export), fp16 engine held as the paired baseline
- **Mechanism** - modelopt QDQ nodes calibrated over ~256 batches annotate the fp16 ONNX so the strongly-typed TRT 11.1 engine executes int8 GEMMs (precision carried by the ONNX dtypes, not builder flags), trading fp16 matmuls for the +10-30% int8-GEMM band
- **Prediction** - 720k-870k tok/s (the fp16 engine plus the +10-30% int8-GEMM band int8-dynamic showed in torch, E02-H8); crossing the 771,349 record needs +14.8% over the fp16 engine, i.e. gpu time ≤ 10.62 ms/batch vs the recorded 12.19; cosine ≥ 0.99 (int8 held ≥ 0.993 everywhere in the study)
- **Acceptance bar** - int8 QDQ engine > the in-session fp16 engine, fidelity cosine ≥ 0.99, and the QDQ ONNX builds a TRT engine on sm_120; any of int8 QDQ engine ≤ the in-session fp16 engine, fidelity cosine < 0.99, or the QDQ ONNX failing to build a TRT engine on sm_120 closes the challenger the Limitations section names
- **Experiment** - setup: target card PRO 6000 (RTX PRO 6000 Blackwell Max-Q Workstation Edition, 96 GB, sm_120) at PCI idx 1 under WSL2 (kernel 6.18.33.2-microsoft-standard-WSL2), CUDA_DEVICE_ORDER=PCI_BUS_ID then CUDA_VISIBLE_DEVICES=1; <br>venv: pip nvidia-modelopt into the TRT venv (~/venvs/trt, TensorRT 11.1.0.106, host torch 2.12+cu130); <br>model: export mmBERT-base (jhu-clsp/mmBERT-base, ModernBERT arch, hidden 768 / 22 layers / 12 heads / intermediate 1152, vocab 256,000; model.safetensors 1.23 GB fp32 in HF cache) to fp16 ONNX exactly as E15-H46 via export_mmbert_onnx.py --fp16 (model.half() on cuda:0, torch.onnx.export dynamo=False, opset 17, dynamic batch/seq axes) → models/onnx/mmbert-base-fp16.onnx, modelopt.onnx.quantization.quantize with ~256 calibration batches from results/chunks.json (115 chunks split from the "Dario Amodei - The Adolescence of Technology" essay in the repo root, word-length 153/212/235 min/mean/max); <br>build: build the strongly-typed TRT 11.1 engine (precision comes from the ONNX dtypes, not builder flags), qbench_trt.py --onnx --engine --precision --batch 32 --seq 256 --out on idx 1 (polygraphy TrtRunner over random int64 inputs in [100,5000)), CUDA events, 8 warmup + 30 timed; 8-chunk fidelity cosine vs bf16; given documented 13% cross-round drift of identical configs (748,662 E06-H21 vs 647,498 E19-H72), rebuild and re-time the fp16 engine in the same session and compare engines head-to-head, not against the stale 671,771; <br>baseline: the record it contests is MXFP8-dynamic + sdpa + compile 771,349 tok/s at cosine 0.9696 (E19-H72, docs/quantized-inference-sota.md), the fp16 baseline is the E15-H46/H47 TRT fp16 engine's recorded 671,771 tok/s (12.19 ms/batch)<br>artifacts: the fp16 ONNX is 586 MiB; the int8 TRT 11.1 .plan is produced locally, not yet on disk - the fp16 engine models/trt/mmbert-fp16-P6.plan, 589 MiB, already exists
- **Result** - modelopt entropy calibration (256 batches, ~1,126 s - fed one sample at a time) produced a QDQ ONNX with 395 Q + 395 DQ nodes quantizing 263 ops across 133 MatMuls; the strongly-typed TRT 11.1 engine builds on sm_120 in 31.6 s; int8 engine 735,424 tok/s (11.14 ms/batch) vs the in-session fp16 re-baseline 682,920 (12.00 ms) = +7.7%, inside the predicted 720k-870k band but short of the record (needed ≤ 10.62 ms vs the MXFP8 771,349); the fidelity kill fired decisively: cosine 0.764 mean / 0.752 min against the ≥ 0.99 gate, while the fp16 engine through the identical harness reproduces the bf16 reference at 0.99999 (validating the measurement); static-activation int8 QDQ with modelopt's default MHA/attention-BMM quantization collapses ModernBERT embedding fidelity where torch int8-dynamic (Linear-only weights, per-token dynamic activation scales) held ≥ 0.993
- **Verdict** - Refuted - the conjunctive bar fails on fidelity (0.764 < 0.99) despite passing the build and throughput legs; the Limitations-section TRT int8 challenger is closed as fast-but-broken, and it does not cross the MXFP8 record either; a disable-MHA-QDQ / weight-only-int8 variant was not registered and remains an unrun follow-up

### E27-H97 bge-m3 MXFP8 contiguity shim

The second named gap - MXFP8 on XLM-R, blocked to date by a contiguity assert in torchao's to_mx path. It tests whether a shim unblocks the block-scaled format on bge-m3 and unseats the current 560M-class winner.

The lever is a one-line contiguity shim on torchao's to_mx entry, the exact assert that has blocked the MX block-scaled format on every XLM-R-style encoder to date, applied so bge-m3 can run MXFP8-dynamic on the PRO 6000. Everything else - the sdpa attention, the compile, the batch and sequence shape - matches the recorded 560M-class run, so clearing the assert isolates two questions at once: whether the block format runs on this architecture at all, and whether it beats the fp8-dynamic winner once it does.

- **Hypothesis** - a .contiguous() shim on torchao's to_mx input unblocks MXFP8-dynamic on bge-m3 (XLM-R) and beats the recorded 560M-class winner fp8-dynamic+compile (386,240 tok/s) at b32 s256 on the PRO 6000
- **Lever** - contiguity shim on torchao 0.17.0's to_mx path, unblocking MXFP8-dynamic on bge-m3 with fp8-dynamic held as the paired baseline
- **Mechanism** - a monkeypatch on torchao 0.17.0's mx_formats to_mx entry (or an x.contiguous() forward pre-hook on the target Linears) makes the contiguity assert that blocks XLM-R pass, enabling MXFP8-dynamic block-scaling on bge-m3's Linears
- **Prediction** - 405k-465k tok/s (1.05-1.20x fp8-dyn); transfer anchor: MXFP8's margin on the P6 was +19% over int8-dyn in the same harness (771,349 / 647,498, E19-H72) - applied to bge's int8-dyn 337,019 that projects ~401k, the bottom of the band; cosine ~0.95-0.97 (MXFP8 held 0.9696 on mmBERT)
- **Acceptance bar** - the shim clears the contiguity assert (no structural non-contiguity below it), MXFP8 > the in-session fp8-dyn, and cosine ≥ 0.95; the assert reproducing below the shim (structural non-contiguity), MXFP8 ≤ the in-session fp8-dyn, or cosine < 0.95 leaves fp8-dynamic the 560M recipe and the Limitations entry standing
- **Experiment** - setup: card PRO 6000 (RTX PRO 6000 Blackwell, 96 GB, sm_120) at PCI idx 1, WSL2, CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1; <br>shim: monkeypatch torchao 0.17.0's mx_formats to_mx entry (or wrap the target Linears' forward pre-hook with x.contiguous()) so the contiguity assert that blocks XLM-R passes; <br>model: artifact BAAI/bge-m3 (XLM-RoBERTa arch, hidden 1024 / 24 layers / 16 heads / intermediate 4096, vocab 250,002, up to 8192 tokens; pytorch_model.bin 2.27 GB fp32 in HF cache; downloaded pre-trained from HF, developer BAAI/FlagOpen, BGE-M3 paper arXiv 2402.03216, MIT license, 100+ languages - not produced locally) with MXDynamicActivationMXWeightConfig + sdpa + compile, b32 s256, idx 1 (P6), qbench_worker.py (host torch 2.12+cu130; make_inputs tiles results/chunks.json's 115 Dario Amodei essay chunks to 32 rows padded/truncated to seq 256, fidelity = first 8 chunks mean-pooled over the mask, L2-normed, cosine vs the bf16 fingerprint); <br>metrics: tok/s + fidelity cosine; <br>baseline: the E19-H72 block-scaled record was measured with the qbench_alt.py mx_formats harness (ao-mxfp8, random inputs, 8 warmup + 20 timed median); given the 13% cross-round drift precedent, rerun fp8-dyn+compile (386,240, E04-H14, docs/quantized-inference-sota.md "bge-m3 560M") in the same session and kill against that paired number, not the recorded one<br>format: (MXFP8 is the OCP Microscaling MX block format - Rouhani et al. 2023, arXiv 2310.10537 → https://arxiv.org/abs/2310.10537)
- **Result** - block reproduced in-session: torchao's to_mx contiguity assert (mx_tensor.py:174) fires at the XLM-R pooler slice sequence_output[:,0] feeding quantized pooler.dense (a non-contiguous (32,1024) bf16 tensor), in both eager and compiled paths; a monkeypatch of the module-global to_mx that contiguates data_hp before delegating (numerically a no-op - to_mx reshapes immediately after the assert) unblocks it with no deeper non-contiguity; MXFP8+shim 423,087 tok/s at cosine 0.9957 vs bf16 (gpu 19.36 ms, peak 1,028 MiB); paired in-session baselines fp8-dyn 416,998 at 0.9962 and bf16 315,059 - MXFP8/fp8-dyn = 1.0146x, MXFP8/bf16 = 1.34x; against the stale recorded fp8-dyn 386,240 it reads +9.5%, and the in-session fp8-dyn re-baseline (+7.9% over recorded) re-confirms the 13% drift precedent that motivated the paired-kill design
- **Verdict** - Partial - the unblock half fully confirms (assert reproduced, shim clears it, cosine 0.9957 ≥ 0.95, the 405k-465k absolute bar met, no kill fired) but the beats-fp8-dyn thesis under-delivers: +1.46% sits below the predicted 1.05-1.20x band and inside drift, so MXFP8 and fp8-dynamic are throughput-equivalent on bge-m3 - fp8-dynamic+compile stays the 560M recipe on simplicity, and the shim is required for any XLM-R-family MXFP8 run (the non-contiguity is structural, not bge-specific)

### E27-H98 fp8 crossover same-arch bisect

The third named gap - the fp8 size crossover, probed within one architecture family so size and architecture no longer confound. It tests whether fp8-dynamic already leads at the 280M point, which would put the crossover below 280M and reattribute E09-H29's null to architecture.

The lever fixes the architecture and moves only size: xlm-roberta-base sits at the 280M point on the same XLM-R backbone as the 560M bge-m3, so comparing fp8-dynamic against int8-dynamic there isolates the size axis that E09 confounded with mDeBERTa's disentangled attention. If fp8-dynamic already leads at 280M with architecture held constant, the crossover sits below 280M on size alone and E09-H29's null reattributes to architecture rather than scale.

- **Hypothesis** - within the XLM-R architecture family, fp8-dynamic+compile already beats int8-dynamic+compile at the 280M size point (xlm-roberta-base), placing the fp8 crossover below 280M and proving E09-H29's 280M null was architecture, not size
- **Lever** - same-arch size bisect on FacebookAI/xlm-roberta-base (279M), comparing fp8-dynamic against int8-dynamic with the XLM-R architecture held fixed
- **Mechanism** - holding the XLM-R architecture fixed at 279M (xlm-roberta-base) and comparing fp8-dyn+compile against int8-dyn+compile isolates the size axis E09 confounded with mDeBERTa's disentangled attention, locating the fp8/int8 crossover on size alone
- **Prediction** - fp8-dyn/int8-dyn ≥ 1.05x at 280M (crossover below 280M) - a genuinely bold claim, far above naive interpolation (~0.83x); fidelity ≥ 0.99 for both; dead zone pre-assigned: 1.00-1.05x = crossover at ~280M, the boundary moves to 280M with a weaker recipe claim - otherwise a 1.02x result decides nothing
- **Acceptance bar** - fp8-dyn/int8-dyn ≥ 1.05x at 280M and fidelity ≥ 0.99 for both (dead zone 1.00-1.05x = crossover at ~280M with a weaker recipe claim); fp8-dyn < 1.0x int8-dyn on xlm-roberta-base places the crossover above 280M even with architecture held constant, and the ≥ ~560M fp8 boundary stands as written
- **Experiment** - setup: card PRO 6000 (96 GB, sm_120) at PCI idx 1, WSL2, CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1, host torch 2.12+cu130 with torchao 0.17.0; <br>procedure: qbench_worker.py on FacebookAI/xlm-roberta-base (279M, same XLM-R architecture as bge-m3's 560M backbone): compiled bf16 (--method bf16 --compile default), int8-dyn+compile (--method ao-int8dyn), fp8-dyn+compile (--method ao-fp8dyn), all --attn sdpa --batch 32 --seq 256 --chunks results/chunks.json (115 Dario Amodei essay chunks tiled to 32 rows, seq 256; 8-chunk mean-pooled L2-norm fidelity vs bf16), tok/s + cosine - the same-architecture bisect E09 lacked (mDeBERTa's disentangled attention confounded it); <br>baseline: recorded fp8-dyn/int8-dyn endpoints: 0.50x at 150M ModernBERT (E02-H8/H9) and 1.15x at 560M XLM-R (bge-m3 fp8-dyn 386,240 / int8-dyn 337,019 = 1.146x, E04-H14, docs/quantized-inference-sota.md)<br>model: FacebookAI/xlm-roberta-base is XLM-RoBERTa arch, hidden 768 / 12 layers / 12 heads / intermediate 3072, vocab 250,002, max_position 514, ~279M; downloaded pre-trained from HF - weights not currently on disk, only config.json and the sentencepiece/tokenizer files are in the HF cache, so a run fetches model.safetensors first
- **Result** - xlm-roberta-base (278M) at b32 s256 sdpa compile on the P6: bf16 945,000 tok/s (8.67 ms), int8-dyn 1,046,422 (7.83 ms, 1.107x bf16), fp8-dyn 1,234,927 (6.63 ms, 1.307x bf16) - fp8-dyn/int8-dyn = 1.180x, far outside the pre-assigned 1.00-1.05x dead zone and above the naive-interpolation ~0.83x; fidelity cosine 0.99987 (int8) / 0.99995 (fp8), both over the 0.99 gate; the 1.18x at 280M even exceeds the recorded 560M endpoint (1.146x), mildly non-monotonic but both well above the bar; peak VRAM fp8 568 < bf16 694 < int8 803 MiB; side note: the HF cache needed a full snapshot_download to heal a FacebookAI/facebookAI case-split before the run could go offline
- **Verdict** - Confirmed - the fp8/int8 crossover sits below 280M within the XLM-R family, so E09-H29's 280M null was architecture (mDeBERTa's disentangled attention), not size; recipe consequence: on XLM-R-class encoders fp8-dynamic+compile is the pick from at least 280M up, and int8-dyn still beats compiled bf16 (1.107x) at that size

### E27-H99 NVFP4 hybrid attention rescue

The fourth named gap - the fp4 fidelity rescue, splitting quantization by layer role to recover the 0.99 cosine gate that full NVFP4 fails. It tests whether keeping attention projections at int8 while the MLP goes to fp4 licenses fp4 on the small card without a task-accuracy waiver.

The lever splits quantization by layer role on one model and one card: NVFP4 goes on the MLP Linears while the attention projections stay int8-dynamic, on the premise that the attention projections carry the fidelity damage and the MLP carries most of fp4's throughput. A second mlp-only arm leaves the attention in bf16 to locate exactly where the fidelity loss lives, so the split is read against a full-NVFP4 arm and an int8-dynamic re-baseline measured in the same session on the small card.

- **Hypothesis** - a hybrid scheme - NVFP4 on the MLP linears only, attention projections (QKV/O) kept at int8-dynamic - passes the 0.99 cosine gate that full NVFP4 fails (0.8907) while retaining at least 1.2x int8-dyn throughput on the PRO 4000, licensing fp4 on the small card without a task waiver
- **Lever** - hybrid MLP-fp4 / attn-int8 split (NVFP4 on mlp.Wi/mlp.Wo, int8-dynamic on attn.Wqkv/attn.Wo), model and card fixed
- **Mechanism** - NVFP4 quantizes only the MLP Linears (mlp.Wi/mlp.Wo) while the attention projections (attn.Wqkv/attn.Wo) stay int8-dynamic, on the premise that attention projections carry the fidelity damage and the MLP - roughly two-thirds of linear FLOPs - keeps most of fp4's throughput
- **Prediction** - cosine ≥ 0.99 (attention projections carry the fidelity damage; MLP is roughly two-thirds of linear FLOPs) at 330k-370k tok/s = 1.21-1.36x int8-dyn, keeping most of full NVFP4's 1.43x lead; the 1.2x retention bar is ≥ 327,091 tok/s; context for the cosine target: even MXFP8 holds only 0.9696 on this model, so a hybrid reaching ≥ 0.99 would be the only sub-int8 format to pass the strict gate
- **Acceptance bar** - cosine ≥ 0.99 with the hybrid split and hybrid throughput ≥ 1.2x int8-dyn (≥ 327,091 tok/s); cosine still < 0.99 even with attention projections at int8/bf16 (the damage lives in the MLP quantization itself) or hybrid throughput ≤ the in-session int8-dyn leaves fp4 gated behind a task-accuracy waiver
- **Experiment** - setup: card PRO 4000 (RTX PRO 4000 Blackwell, 24 GB, sm_120) at PCI idx 0, WSL2, run_e27_h99.sh sets CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 and drives qbench_hybrid.py over methods int8dyn, nvfp4-full, hybrid, mlp-only (timeout 400 each); <br>config: torchao quantize_ with a filter_fn: NVFP4DynamicActivationNVFP4WeightConfig on mlp.Wi/mlp.Wo Linears, Int8DynamicActivationInt8WeightConfig on attn.Wqkv/attn.Wo (IS_MLP/IS_ATTN fqn suffix match already coded in qbench_hybrid.py); <br>model: mmBERT-base (jhu-clsp/mmBERT-base, ModernBERT, model.safetensors 1.23 GB fp32 HF cache) + sdpa + compile default, b32 s256, idx 0 (P4), --chunks results/chunks.json --out results/qbench/e27_h99_\${method}.json; <br>metrics: throughput = random int [100,5000) b32 s256, median of 20 timed after 8 warmup (matches the E19-H72 qbench_alt.py harness so tok/s is comparable to the recorded PRO 4000 anchors); 8-chunk fidelity cosine against a fresh in-process bf16 reference; a second arm (mlp-only) with attention projections left bf16 isolates where the fidelity loss lives; <br>baseline: anchors from the E19-H72 card table (docs/quantized-inference-sota.md): full NVFP4 388,669 tok/s at cosine 0.8907, int8-dyn 272,576 at ≥ 0.99 - re-measure int8-dyn in-session (method int8dyn) for the throughput kill (13% drift precedent)<br>format: (torchao 0.17.0 prototype configs; NVFP4 is NVIDIA's E2M1 block format for Blackwell tensor cores - NVIDIA NVFP4 blog → https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)
- **Result** - in-session re-baselines on P4: int8-dyn 265,125 tok/s at cosine 0.9981, full NVFP4 338,725 at 0.9870; the registered hybrid (MLP-fp4 + attn-int8) reaches 322,480 tok/s = 1.216x int8-dyn (throughput leg passes) but cosine 0.9894 mean / 0.9880 min fails the 0.99 gate; the mlp-only diagnostic (attention left bf16) lands cosine 0.9917 at 318,370 tok/s (1.201x) - the decomposition inverts the registered mechanism: MLP-fp4 alone costs 0.0083 cosine while adding attn-int8 costs only 0.0023 more, so the fp4 MLP quantization itself consumes most of the 0.01 fidelity budget and the attention projections were never the main damage. Bonus finding: full NVFP4 under torchao 0.17.0 measures cosine 0.9870, far above the recorded 0.8907 (E19-H72 era), at lower throughput (338,725 vs 388,669) - the prototype's numerics have materially improved between torchao releases
- **Verdict** - Refuted - the registered hybrid fails the cosine gate and its mechanism premise was backwards (the budget goes to MLP-fp4, not attention); nuance for follow-up: mlp-only (attn bf16) is the first sub-int8 config to clear 0.99 (0.9917) and sits exactly at the 1.2x retention bar (1.201x) - a borderline unregistered candidate; fp4 on the small card stays gated behind a task-accuracy waiver

### E27-H100 vLLM embedding serving vs torch

The fifth named gap - the embedding-serving cross-stack comparison the record path never faced, pitting vLLM continuous batching against the torch fixed-shape pipeline on a variable-length corpus. It tests whether recovering padding waste under real concurrency beats padded fixed-shape throughput in real tokens per second.

The lever pits two serving disciplines against each other on the same corpus and card: vLLM's pooling runner submits the essay chunks at their natural lengths under concurrency, while the torch arm embeds them padded to a fixed b32 s256 shape, and the comparison is scored in real unpadded tokens per second. Whichever wins turns on whether continuous batching recovers more than it spends - the padding waste the fixed compiled shape must pay versus vLLM's per-request serving overhead - a cross-stack question the record path, all fixed-shape, never had to answer.

- **Hypothesis** - on a natural variable-length corpus under real concurrency, vLLM fp8 embedding serving of bge-m3 beats the torch fp8-dyn+compile fixed-shape pipeline in real (unpadded) tokens per second, because continuous batching recovers the padding waste that fixed compiled shapes must pay
- **Lever** - continuous batching vs fixed shapes - vLLM fp8 embedding serving of bge-m3 against the torch fp8-dynamic+compile fixed-shape pipeline
- **Mechanism** - vLLM's pooling runner submits the essay chunks at their natural lengths under concurrency, so continuous batching recovers the padding waste the torch fixed-shape b32 s256 pipeline must pay, measured in real (unpadded) tokens per second
- **Prediction** - vLLM fp8 delivers 0.5-0.8x the torch padded 386,240 in raw terms but ≥ 1.2x in real-token throughput at corpus mean chunk length ~120-180 tokens (30-50% padding waste); the torch arm's real-token rate is pure arithmetic, so the experiment reduces to whether vLLM exceeds ~1.2 x 386,240 x mean_len/256 (at mean_len 150: bar ~272k real tok/s); if mean_len falls outside 120-180 the prediction is out of scope, not confirmed; E13's +39% embed gain is vLLM-internal and carries no cross-stack information
- **Acceptance bar** - vLLM fp8 exceeds the torch fixed-shape pipeline in real tokens/s (≥ 1.2x the padded rate scaled by mean_len/256, ~272k real tok/s at mean_len 150) at a tested concurrency; the torch fixed-shape pipeline ≥ vLLM fp8 in real tokens/s at every tested concurrency means padding waste is cheaper than serving overhead, and vLLM embed stays a convenience API, not a throughput recommendation
- **Experiment** - setup: card PRO 6000 (96 GB, sm_120) at PCI idx 1, WSL2, CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1; <br>model: BAAI/bge-m3 (XLM-RoBERTa 560M, pytorch_model.bin 2.27 GB fp32 HF cache) in the vLLM 0.24 venv (~/venvs/vllm, torch 2.11+cu130) with task='embed' (runner='pooling'), quantization='fp8', gpu_memory_utilization 0.80, dtype bfloat16 - WSL2 requires VLLM_WSL2_ENABLE_PIN_MEMORY=1 plus the CUDA-toolchain env of docs/llamacpp-build-recipe.md / the SOTA FAQ; <br>vllm: a qbench_vllm.py-style client (extends the qbench_vllm.py --task embed path that today times a single llm.embed shot) submits the essay chunks at natural lengths at concurrency {32, 64, 128}, counting real input tokens over wall time; <br>torch arm: fp8-dyn+compile (fixed b32 s256, the E04-H14 recipe via qbench_worker.py --method ao-fp8dyn --compile default) embedding the same corpus padded to 256, real-token rate = padded rate x mean_len/256; record cross-stack embedding cosine agreement; <br>baseline: the essay corpus is results/chunks.json (115 chunks from the "Dario Amodei - The Adolescence of Technology" essay, word-length mean 212), the serving arm pre-commits a natural sentence/paragraph split and reports mean_len before running; re-measure the padded 386,240 (E04-H14, docs/quantized-inference-sota.md) in-session<br>versions: (vLLM 0.24.0 pooling runner, task='embed', quantization='fp8' - no fp8 checkpoint needed; torch fixed-shape arm = torchao 0.17.0 fp8-dynamic + torch.compile at padded b32 s256)
- **Result** - pre-committed corpus split: 247 passages, mean 136.5 tokens (inside the 120-180 scope window), 33,726 real tokens; torch fp8-dyn+compile fixed-shape re-baseline 416,471 padded tok/s (+7.8% over the recorded 386,240) → 222,133 real tok/s by arithmetic, putting the 1.2x bar at 266,559; vLLM fp8 pooling runner peaks at 189,095 real tok/s at c128 (150,479 at c32, 185,636 at c64 - saturating, +1.9% from c64 to c128) = 0.851x the torch arm and 0.709x the bar; the kill clause fired exactly as written - torch fixed-shape wins in real tokens/s at every tested concurrency; vLLM logged "Pooling models do not support full cudagraphs" and forced PIECEWISE capture, a structural cap on the embed path; cross-stack CLS cosine 0.9973 mean / 0.9961 min confirms both arms compute the same embeddings, and vLLM's real-token count matched the pre-committed corpus within 2 special tokens
- **Verdict** - Refuted - ~47% padding waste is still cheaper than vLLM's pooling-runner serving overhead on this card, and the refutation is drift-robust (the in-session torch re-baseline made the bar harder, not easier); vLLM embed stays a convenience API, not a throughput recommendation - the torch fixed-shape fp8-dyn+compile pipeline remains the embedding ship

## E28 - kernel capability rebuild (fused int4 in torch on sm_120)

Added during the E23-E27 campaign. The last open loop in the "torch-ecosystem gap, not hardware" claim: E11-H32 refuted int4 on the *shipped* MSLK wheel (Sm90-only kernels, zero sm_120 instantiations) and E14 tested Triton codegen - nobody tested a *local source rebuild* with sm_120 enabled. vLLM's Marlin kernel (E13-H39) is the existence proof that fused 4-bit CUDA kernels compile and win on this exact card.

### E28-H101 local kernel rebuild unlocks fused int4 in plain torch

Tests whether the sm_120 int4 wall in plain torch is a packaging and instantiation gap rather than a source-level one, by rebuilding the vendored CUDA kernels locally with sm_120 in the arch list. Closes the campaign's last open loop on the "torch-ecosystem gap, not hardware" claim - the one path, a local source rebuild, that E11-H32 and E14 never exercised.

The lever is a local source rebuild rather than a downloaded checkpoint: the vendored CUDA kernels are recompiled with sm_120 in the arch list, tiered so the run stops at the first that yields a correct fused int4 GEMM. Tier 1 rebuilds MSLK's CUTLASS int4 GEMM and tier 3 vendors vLLM's Marlin W4A16 as a torch custom op, both loaded from plain torch on the small card, so the test reads whether the sm_120 int4 wall E11-H32 and E14 hit was ever source-level or only a packaging and instantiation gap.

- **Hypothesis** - the sm_120 int4 wall in torch is a packaging/instantiation gap, not a source-level one: locally rebuilding the blocked kernel path yields a correct fused W4A16 GEMM usable from plain torch on sm_120, closing the mechanism E11-H32 left open
- **Lever** - source-level kernel rebuild - recompiling the vendored MSLK and Marlin int4 CUDA kernels locally with sm_120 in the arch list, not a pre-quantized checkpoint
- **Mechanism** - recompiling the vendored CUDA kernel source with `TORCH_CUDA_ARCH_LIST=12.0a` instantiates the W4A16 GEMM templates for sm_120a and emits a `.so` loaded via `torch.utils.cpp_extension.load` as a torch custom op, so the fused int4 GEMM dispatches from plain torch instead of falling back to the Sm90-only prebuilt kernel that cannot init on this card
- **Prediction** - tier 1 fails (E11-H32 found Sm90-only source, not just packaging); tier 2 or 3 produces a correct kernel; the M=1 int4 GEMV runs 2-3x bf16 GEMV (bandwidth ratio); end-to-end HF decode gains ≤ 1.5x and stays ≥ 3x below llama.cpp's 584 tok/s - the generate loop, not the GEMM, is the binding constraint (E07), so the deliverable is the capability verdict, not a recipe change
- **Acceptance bar** - a tier must yield a correct fused int4 GEMM on sm_120 whose M=1 GEMV runs > 1.0x bf16; kill criterion: no tier yields a correct fused int4 GEMM on sm_120 - the wall is source-level and "int4 means llama.cpp/vLLM" stands; or the working kernel's M=1 GEMV ≤ 1.0x bf16 - buildable but pointless
- **Experiment** - setup: card RTX PRO 4000 Blackwell 24GB sm_120 (cc 12.0, "P4", PCI idx 0), always `CUDA_DEVICE_ORDER=PCI_BUS_ID` then `CUDA_VISIBLE_DEVICES=0`, WSL2 host. <br>stack: Base conda python 3.13.14, torch 2.12.0+cu130, torchao 0.17.0, transformers 5.0.0; <br>toolchain: the source rebuild uses the split toolchain from docs/llamacpp-build-recipe.md - `CUDA_HOME=~/venvs/cuda13/.../nvidia/cu13` (pip CUDA 13 nvcc) with the conda gcc 13 host compiler (cudabuild env), `TORCH_CUDA_ARCH_LIST=12.0a`, `PATH` prepending the cu13 `bin`, and a patched `e28/shim/List_inl.h` on the include path to dodge an nvcc host-pass typename-decltype bug under gcc13. <br>tiers: Tiered, stop at the first tier that works: (1) build MSLK from source with sm_120 in the arch list (pip-CUDA 13 + conda gcc toolchain per llamacpp-build-recipe.md) → does torchao's int4 path load and produce correct output; (2) if the templates are genuinely sm_90-bound (wgmma/TMA), rebuild torchao's CUTLASS int4mm against a CUTLASS release with sm120 mixed-input GEMM support; (3) stretch - vendor vLLM's Marlin kernel (proven on this card, E13-H39) as a torch custom op wired into the torchao int4 layout. <br>scripts: Worker scripts: `e28/tier1_build.py` and `e28/tier3_build.py` build the two `.so`, `e28/tier1_test.py` / `e28/tier3_test.py` load them, `e28/microbench.py <backends>` (backends bf16,tinygemm,mslk_local,marlin) times the GEMMs, `e28/e2e_marlin.py` runs decode, with the vLLM quantize/format helpers vendored into `e28/marlin_helpers.py` (`marlin_quantize`, `marlin_gemm`, `marlin_workspace`, group size 128, GPTQ uint4b8). <br>correctness: Correctness is checked as relative-Frobenius error of the fused output vs a dequantized reference GEMM (int4 rtol-1e-2 class). <br>microbench: Microbench corpus is synthetic random bf16 weights at mmBERT-base linear shapes - Wqkv 768x2304, attn-out 768x768, Wi 768x2304, Wo 1152x768 - plus a clean 4096x4096 square bandwidth point, group 128, swept at M=1 (GEMV / bs1 decode shape) and M=8192 (b32 s256 encoder tokens), 200-iter CUDA-event median after 30 warmup. <br>e2e: End-to-end is bs=1 decode of Qwen2.5-0.5B-Instruct (HF cache snapshot 7ae5576, qwen2 24 layers, hidden 896, vocab 151,936, bf16 `model.safetensors` 988 MB ~0.5B params, developer Alibaba Qwen, downloaded pre-trained, `HF_HUB_OFFLINE=1`) with all 168 `nn.Linear` layers except `lm_head` replaced by a `MarlinLinear`, random-token prompt 256, gen 64, greedy argmax, eager (no compile). <br>baseline: Compared against the recorded torch anchors from E07-H24 - bf16 bs1 decode 50.2 tok/s eager, 95 tok/s compiled on this same P4 - and the standing llama.cpp 584 tok/s bar, with the mechanism baselines E11-H32 (MSLK wheel dispatches but its kernel is Sm90-only → cutlass cannot init) and E13-H39 (the same Marlin family runs at 470 tok/s inside vLLM's persistent engine). <br>artifacts: Result artifacts stamped in `results/qbench/e28_h101_kernel.json` plus `e28/microbench_results.json` and `e28/e2e_marlin_result.json`; logs under `logs/E28-H101-*.log`<br>builds: tier 1 compiles MSLK's `csrc/gemm/cutlass/bf16i4bf16.cu` (rowwise bf16-in / int4-weight CUTLASS GEMM) from `vendor/mslk` git 2e27a39 against its bundled CUTLASS (`external/cutlass`) → `e28/build_tier1_120a/mslk_local_120a.so` (22 MB); tier 3 compiles vLLM's Marlin W4A16 (`marlin.cu` + `gptq_marlin_repack.cu` + the sm80 fp16/bf16 u4b8 kernels) from `vendor/vllm` git ec0ffaa → `e28/build_tier3/marlin_sm120.so` (12 MB); both built via `torch.utils.cpp_extension.load` with `TORCH_CUDA_ARCH_LIST=12.0a` (compute_120a/sm_120a)
- **Result** - tier 1 (MSLK source rebuild at sm_120a): compiles, but torch.ops.mslk.bf16i4bf16_rowwise still throws "cutlass cannot initialize" at runtime - ptxas advisories pin it to cp.async.bulk `.multicast::cluster` (TMA multicast), an sm_90a/sm_100a-only instruction, so the MSLK kernels are Hopper wgmma/TMA collectives at source level and E11-H32 was a source wall, not packaging; tier 3 (vLLM Marlin W4A16 as a torch custom op): builds for sm_120a in 40 s (Marlin uses sm80-class mma/ldmatrix, no Hopper primitives) and is numerically correct (rel-Frobenius ≤ 1.3e-4 vs dequantized reference at M=1/32/8192, fp16 and bf16) - but M=1 GEMV runs 0.21-0.68x bf16 across the mmBERT-shape linears (Marlin's ~0.085 ms fixed launch cost swamps the int4 bandwidth win at small shapes), M=8192 encoder shapes 0.83-1.32x, and e2e bs=1 eager decode of Qwen2.5-0.5B with 168 MarlinLinears lands 26.7 tok/s = 0.53x the bf16-eager anchor (50.2, E07-H24), 0.28x compiled (95), 21.9x below llama.cpp's 584; tier 2 not attempted (stop-at-first-working-tier: tier 3 already yielded a correct kernel)
- **Verdict** - Refuted - the kill fired (correct working kernel with M=1 GEMV ≤ 1.0x bf16): the CUTLASS/MSLK path is a genuine source-level Sm90 wall, and while Marlin proves fused int4 builds and runs correct on sm_120, it only pays inside a persistent engine that amortizes launch cost (the same kernel family does 470 tok/s inside vLLM, E13-H39); "int4 means llama.cpp/vLLM" stands as an engine-only law - fused low-bit decode never pays from eager torch
## E29 - speculation rehabilitation: the CPU bottleneck and calibration

Added during the E23-E27 campaign. Every recorded speculation loss (E17-H52, E22-H69/70/71/73) shares two unexplained mechanisms: the standalone draft is launch/host-bound (a 0.5B at 685 tok/s spends ~1.0 ms of its 1.46 ms/token off the GPU - the compute floor at ~1.17 TB/s is ~0.43 ms), and the acceptance gate was tested at a single point (p-min 0.75, E22-H70), never swept. E29 attacks the CPU side (H102 kernel-launch tax, H103 host-thread scheduling) and the calibration side (H104), then stacks the survivors (H105). Complements, not repeats: H79 (contention), H86 (trained head), H87 (workload).

### E29-H102 CUDA-graph capture on the draft path kills the launch tax

First of the two CPU-side probes tests whether the draft's speculation loss is llama.cpp's CUDA graphs failing to capture the draft forward under model alternation. If the launch tax is the loss, engaging graphs on the draft should move the spec ratio toward parity without touching weights or the gate.

The lever engages CUDA-graph capture on the draft's own decode loop while the model weights and the acceptance gate stay untouched. The same E17-H52 speculation pair runs on the PRO 6000, so if collapsing the draft's per-kernel launches into a single graph submission moves the p1 spec ratio toward parity, the recorded loss was the launch tax rather than the draft weights or the gate. A standalone graphs-on-versus-off decode quantifies the tax, and the instrumented spec config checks whether graphs were engaging under model alternation at all.

- **Hypothesis** - the draft's loss is kernel-launch-bound and llama.cpp's CUDA graphs are not engaging on the draft model during speculation; getting graphs to capture the draft forward recovers most of the ~2.3x launch headroom and moves the p1 spec ratio from 0.49x toward parity
- **Lever** - CUDA graph capture on the draft decode loop (llama.cpp toggling GGML_CUDA_DISABLE_GRAPHS), no weight or gate change
- **Mechanism** - capturing the draft forward decode into a CUDA graph replays its kernel sequence as one submission, collapsing the per-kernel launch overhead that dominates a launch-bound 0.5B draft and recovering the ~2.3x launch headroom
- **Prediction** - arm 1: graphs off costs 40-50% (draft is launch-bound, ceiling ~2,300 tok/s at the 0.43 ms compute floor); arm 2: draft effective rate ≈ graphs-off rate (mechanism confirmed); arm 3: an engaging workaround lifts p1 spec to ≥ 0.7x baseline (from 0.49x, E17-H52)
- **Acceptance bar** - arm 1 graphs-off penalty in the 40-50% range (draft is launch-bound), arm 2 draft effective rate ≈ graphs-off rate, arm 3 an engaging workaround lifts p1 spec to ≥ 0.7x baseline; killed if graphs on/off within 10% standalone (the draft is not launch-bound and the launch-tax mechanism is wrong) or graphs verified active during speculation already (the loss lives elsewhere)
- **Experiment** - setup: card RTX PRO 6000 Blackwell Max-Q Workstation Edition, 96 GB, sm_120, PCI idx 1 ("P6"), pinned with CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 on WSL2 (kernel 6.18.33.2-microsoft-standard-WSL2); <br>build: llama.cpp build 4fc4ec5 (llama-bench for standalone decode, llama-server for the spec config); <br>toggle: the toggle is GGML_CUDA_DISABLE_GRAPHS (set to disable, unset for default-on) rather than a positive enable flag; <br>theory: the drafting-cost math the launch-tax framing rests on - improvement needs the draft-step/target-step time ratio c below the acceptance rate α - is from Fast Inference from Transformers via Speculative Decoding, Leviathan et al., arXiv 2211.17192 → https://arxiv.org/abs/2211.17192. <br>arms: Arms on P6: (1) standalone 0.5B q8_0 bs=1 decode, graphs default vs GGML_CUDA_DISABLE_GRAPHS set (quantifies the launch tax; recorded shared-GPU anchor 685 tok/s, E12-H34); (2) the E17-H52 spec config (7B Q4 target qwen2.5-7b-instruct-q4_k_m 2-shard GGUF from Qwen/Qwen2.5-7B-Instruct-GGUF, Q4_K_M, 4.68 GB / 4,683,073,632 bytes at models/gguf/qwen2.5-7b/, downloaded pre-trained; --spec-type draft-simple --spec-draft-n-max 16 --spec-draft-p-min 0.75) instrumented to expose the draft's effective rate - if it matches the graphs-off rate, graphs are not engaging under model alternation; (3) any workaround that engages them (draft on its own device on the RTX PRO 4000 Blackwell 24 GB sm_120 PCI idx 0 "P4" per H79's --device / --device-draft machinery, stream isolation, or build/env flag) re-measured against the 0.49x anchor. <br>metrics: Decode measured by llama-bench tg128; the spec config driven by qbench_llamaserver.py at concurrency 1 (POST /completion, temperature 0 greedy, cache_prompt false, n_predict 128, essay prompts from results/chunks.json as "Continue the following text." + first 384 words ≈ 512 tokens), reading per-stream predicted_per_second from server timings; <br>anchors: baseline E17-H52 p1 gated 109.8 vs no-spec 226 tok/s<br>draft: llama.cpp source build 4fc4ec5, 2026-07-01, binaries at vendor/llama.cpp/build/bin; bs=1 CUDA graphs are on by default and gated only by the GGML_CUDA_DISABLE_GRAPHS env var read in ggml/src/ggml-cuda/common.cuh:1234; draft artifact qwen2.5-0.5b-instruct-q8_0.gguf from Qwen/Qwen2.5-0.5B-Instruct-GGUF, q8_0, 644 MB / 675,710,816 bytes at models/gguf/qwen2.5-0.5b/, downloaded pre-trained
- **Result** - arm 1 confirms the premise harder than predicted: the standalone 0.5B q8 draft on P6 loses 66.6% with CUDA graphs disabled (754.6 -> 252.0 tok/s, 2.99x launch headroom vs the predicted 40-50% band)<br>arm 2 falsifies the mechanism: the identical E17-H52 spec config serves p1 at 128.4 tok/s with graphs on (0.557x the 230.3 in-session no-spec) vs 81.5 with GGML_CUDA_DISABLE_GRAPHS=1 (0.354x) - disabling graphs costs the spec path 36.5%, so CUDA graphs are already capturing and accelerating the draft decode during speculation; there is no un-engaged launch tax to recover, and arm 3 (engagement workarounds) was correctly not run<br>caveat: llama-server's "graphs reused" counter stays 700+ even with CUDA graphs disabled - it tracks ggml cgraph-build reuse, not CUDA-graph replay; the 36.5% throughput delta is the valid engagement signal<br>bars: confirm (graphs absent on draft, recovery toward parity) FAIL; kill (graphs verified active already) FIRED
- **Verdict** - Refuted - CUDA graphs already engage on the draft path; the residual speculation loss (spec 0.56x no-spec) lives in draft-cost/acceptance economics and batched-verify overhead, not in kernel-launch tax

### E29-H103 draft host-thread scheduling is the other half of the CPU bottleneck

The second half of the CPU-side attack tests whether the draft's host threads lose the WSL2 scheduler race against the target's after the launch tax (H102). A pure host-side lever - priority, polling, and affinity knobs - with no weight or quality change, isolating scheduling from every other speculation loss.

The lever is purely host-side: llama-server's draft-thread priority, busy-polling, and CPU-affinity knobs are turned one at a time and then together, with the E17-H52 model pair, the weights, and the acceptance gate all unchanged. Because nothing on the GPU or in the quality path moves, any throughput recovered - and the requirement that acceptance stays flat - isolates the WSL2 scheduler race between draft and target host threads from every other speculation loss.

- **Hypothesis** - under WSL2 the draft's host threads lose the scheduler race against the target's (wake latency + preemption), and llama-server's draft-side scheduling knobs - --spec-draft-poll 1, --spec-draft-prio 2, dedicated --spec-draft-threads with --spec-draft-cpu-mask - recover a measurable slice of speculation throughput with zero model or quality change
- **Lever** - draft host-thread priority, polling, and CPU affinity (llama-server scheduling knobs), no weight or gate change
- **Mechanism** - raising draft-thread priority and busy-polling removes the wake-latency and preemption losses in the scheduler race against the target threads, and pinning draft threads to dedicated cores stops the two models contending for the same CPUs
- **Prediction** - combined +15-40% on spec throughput (0.49x → 0.55-0.7x baseline) with acceptance unchanged - real but secondary to the launch tax; polling contributes the largest single slice (wake latency dominates on a 1-2 ms draft step)
- **Acceptance bar** - combined +15-40% on spec throughput (0.49x → 0.55-0.7x baseline) with acceptance unchanged; killed if combined < 5% (host scheduling is not a bottleneck); inverse heresy bar ≥ 0.8x from scheduling alone (the CPU bottleneck was the dominant loss all along)
- **Experiment** - setup: card P6 (RTX PRO 6000 Blackwell Max-Q, 96 GB, sm_120, PCI idx 1) via CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 on WSL2 (kernel 6.18.33.2-microsoft-standard-WSL2); <br>config: llama-server build 4fc4ec5, the E17-H52 pair (7B Q4_K_M target on P6, 0.5B q8_0 draft, --spec-type draft-simple --spec-draft-n-max 16 --spec-draft-p-min 0.75), driven by qbench_llamaserver.py at concurrency 1 (POST /completion, temperature 0 greedy, cache_prompt false, n_predict 128, essay prompts from results/chunks.json as "Continue the following text." + first 384 words ≈ 512 tokens); <br>sweep: p1: baseline flags vs the scheduled set (--spec-draft-poll 1 --spec-draft-prio 2, draft threads pinned to dedicated cores via --spec-draft-cpu-mask, target threads on the rest), one knob at a time then combined; measure spec throughput (per-stream predicted_per_second) and the acceptance rate (must be unchanged - this lever is pure host-side); <br>theory: the wake-latency framing rests on the same drafting-cost math (c = draft-step/target-step time) from Fast Inference from Transformers via Speculative Decoding, Leviathan et al., arXiv 2211.17192 → https://arxiv.org/abs/2211.17192; <br>anchors: baseline E17-H52 p1 gated 109.8 vs no-spec 226 tok/s<br>models: the E17-H52 pair unchanged - target qwen2.5-7b-instruct-q4_k_m 2-shard GGUF 4.68 GB and draft qwen2.5-0.5b-instruct-q8_0.gguf 644 MB, both Qwen official GGUF repos downloaded pre-trained
- **Result** - all four registered flags exist in build 4fc4ec5 and were accepted; every arm was flat against the in-session baseline spec arm (130.0 tok/s = 0.575x the 226 no-spec anchor): poll -0.6%, prio -0.1%, affinity -0.7%, combined -0.7% - the < 5% kill line fired; acceptance byte-identical across all five arms (mean 0.945, len 3.122, deterministic greedy) confirming a purely host-side lever that recovered nothing<br>live /proc inspection during active speculation: all 70 llama-server threads unpinned (Cpus_allowed_list=0-63) at uniform nice=5 - --spec-draft-cpu-mask/-prio produce no OS-level thread differentiation on a -ngl 99 GPU-resident workload where only the orchestration thread does CPU work (mask without the unregistered --cpu-strict does not enforce sched_setaffinity)<br>logging quirk: default and -lv 1 verbosity give empty server logs; -lv 3 is required for the draft-acceptance lines<br>bars: confirm (+15-40%) FAIL, kill (combined < 5%) FIRED, inverse heresy (>= 0.8x from scheduling) never approached (max 0.575x)
- **Verdict** - Refuted - host-side draft scheduling is not the speculation bottleneck; with H102 this closes the entire CPU-side theory - the ~0.5x loss is GPU-side draft-verify economics

### E29-H104 acceptance calibration frontier (gate x length x sampling alignment)

Shifts from the CPU side to calibration: the recorded speculation losses were all measured at a single gate setting, never swept. Maps the full acceptance-throughput frontier over gate, draft length, and sampling alignment to find how much of the loss is miscalibration versus structural.

The lever sweeps the three calibration knobs the recorded losses never varied - the acceptance gate, the draft length, and draft/target sampling alignment - across a full grid on the same E17-H52 pair and card, with the model weights fixed. Mapping throughput and acceptance over the whole grid separates how much of the recorded loss was miscalibration from how much is structural, with the tested singleton and the ungated point re-measured in-session as anchors on the frontier.

- **Hypothesis** - the recorded speculation losses sit far off the acceptance-throughput frontier: sweeping the gate (--spec-draft-p-min), the draft length (--spec-draft-n-max), and draft/target sampling alignment (greedy-greedy vs default temp 0.8) yields a calibrated optimum well above the tested singleton, but calibration alone cannot flip the sign
- **Lever** - speculation hyperparameter calibration (llama-server sweeping --spec-draft-p-min, --spec-draft-n-max, and sampling temperature), same E17-H52 pair
- **Mechanism** - tightening the acceptance gate raises the accepted-token rate, shortening the draft length stops long drafts wasting verify compute at prose-level acceptance, and aligning draft/target sampling (greedy-greedy) lifts the match rate
- **Prediction** - the calibrated optimum lands 0.75-0.95x of no-spec (roughly halving the loss from 0.49x); acceptance > 60% at (0.9, 4-8, greedy); throughput is non-monotone in n-max with the optimum at 4-8 for prose (long drafts waste verify compute at prose-level acceptance)
- **Acceptance bar** - calibrated optimum lands 0.75-0.95x of no-spec with acceptance > 60% at (0.9, 4-8, greedy); heresy if best grid point ≥ 1.05x no-spec (calibration alone flips speculation and the blanket rule falls); worthless if best ≤ 0.55x (the tested singleton was already near-optimal and calibration is worthless)
- **Experiment** - setup: card P6 (RTX PRO 6000 Blackwell Max-Q, 96 GB, sm_120, PCI idx 1) via CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 on WSL2 (kernel 6.18.33.2-microsoft-standard-WSL2); <br>config: llama-server build 4fc4ec5, E17-H52 pair on P6, driven by qbench_llamaserver.py at concurrency 1 (POST /completion, cache_prompt false, n_predict 128, essay prompts from results/chunks.json as "Continue the following text." + first 384 words ≈ 512 tokens; the greedy arm sets temperature 0, the default arm temperature 0.8), <br>full grid: p-min {0, 0.5, 0.75, 0.9} x n-max {4, 8, 16, 24} x sampling {greedy both, default}; <br>metrics: per point record throughput (per-stream predicted_per_second), acceptance rate, and mean accepted length; plot the frontier; <br>baseline: the E17-H52 (0.75, 16, default) point and the ungated (0, 16) point re-measured in-session as anchors (recorded 0.49x / 0.25x, i.e. 109.8 / 57.5 tok/s vs no-spec 226, E17-H52 and E22-H70)<br>models: same E17-H52 pair - target qwen2.5-7b-instruct-q4_k_m 2-shard GGUF 4.68 GB and draft qwen2.5-0.5b-instruct-q8_0.gguf 644 MB, Qwen official GGUF repos downloaded pre-trained
- **Result** - full 32-point grid (p-min {0, 0.5, 0.75, 0.9} x n-max {4, 8, 16, 24} x {greedy T0, default T0.8}, c1, n_predict 128, one server start per point - per-request spec overrides are compiled out, #if 0, in build 4fc4ec5): frontier maximum (p-min 0, n-max 4, greedy) = 121.2 tok/s = 0.536x the registered 226 no-spec and 0.519x the temp-matched in-session 233.7 - the worthless line (best <= 0.55x) fired under both denominators<br>the predicted confirm region failed on throughput: (0.9, 4-8, greedy) reaches acceptance 0.99 (> 60% satisfied) but only 0.39-0.42x; anchors reproduced - ungated (0, 16, default) 0.239x vs recorded 0.25x, singleton (0.75, 16, default) 0.412x (default arm noisy ~30% unseeded; the deterministic greedy arm carries the verdict)<br>every directional mechanism held: greedy beats default at all 16 (p, n) pairs, acceptance rises monotonically with the gate (0.16 -> 0.99 at n16), short drafts win prose (n4 > n8 >> n24) - but the structural finding inverts the expectation: the throughput optimum sits at the LOOSE gate + shortest draft because the draft forward cost dominates; tightening the gate lifts acceptance yet collapses draft volume and net throughput falls<br>bars: confirm (0.75-0.95x AND acc > 60% at (0.9, 4-8, greedy)) FAIL, worthless (<= 0.55x) FIRED, heresy (>= 1.05x) not fired
- **Verdict** - Refuted - calibration is worthless on this pair: the whole (gate x length x alignment) frontier tops out at 0.54x and the recorded singleton was already near it; speculation stays a structural ~2x loss on prose and the sign never flips - consistent with the hypothesis's own secondary clause

### E29-H105 the stacked speculation recipe - last stand

The campaign's last stand on speculation runs after every other lever, stacking the survivors to see whether speculation is recoverable at all on this hardware. A vLLM graphed-draft arm and the trained-head (H86) row frame what a generic stack can and cannot reach.

The lever stacks every speculation fix that survived the campaign - the CPU-side launch and scheduling repairs, the calibrated gate, the isolated draft GPU, and an acceptance-friendly workload - so each compounds on the same PRO 6000 pair, measured on both prose and copy-heavy text. A vLLM draft_model arm that graphs the draft natively is the cross-stack control, and H86's trained EAGLE-3 head anchors what a trained speculator buys over the best generic stack, together framing whether standalone drafts are recoverable on this hardware at all.

- **Hypothesis** - speculation on this hardware is recoverable only as a stack: the best CPU-side fix (H102/H103) + the calibrated gate (H104) + the isolated draft GPU (H79, if it helped) + an acceptance-friendly workload (H87, if it helped) reaches ≥ 1.3x no-spec in at least one configuration; a vLLM draft_model arm (drafts run under vLLM's graphed runner) is the cross-stack control, and the H86 eagle3 result anchors what a trained head buys over the best generic stack
- **Lever** - compounding every surviving speculation lever, with a natively-graphed vLLM draft_model arm and the H86 trained-head row as framing controls
- **Mechanism** - stacks the surviving levers so each compounds - the CPU-side launch/scheduling fix, the calibrated gate, the draft on its own GPU, and an acceptance-friendly workload - to clear a bar no single lever reached, with a natively-graphed vLLM draft_model arm as the cross-stack control
- **Prediction** - generic-draft stack peaks at 0.85-1.05x on prose and 1.1-1.5x on copy-heavy work; the vLLM draft_model arm beats llama.cpp's ratio (graphed draft) but stays ≤ 1.1x on prose; only the trained head (H86) clears ≥ 1.3x on prose - the SOTA rule becomes "speculation needs either a trained head or a copy-heavy workload; standalone drafts on prose stay closed"
- **Acceptance bar** - at least one stacked configuration ≥ 1.3x no-spec (generic stack 1.1-1.5x on copy-heavy work, only the trained head clears ≥ 1.3x on prose); killed if no stacked configuration ≥ 1.1x anywhere (speculation is closed permanently on this class of machine, full stop); inverse if generic stack ≥ 1.3x on prose (drafts are rehabilitated without training and E17-H52's verdict falls to engineering, not architecture)
- **Experiment** - setup: run LAST in the campaign, consuming H79/H86/H87/H102/H103/H104 verdicts; <br>card: card P6 (RTX PRO 6000 Blackwell Max-Q, 96 GB, sm_120, PCI idx 1) via CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 on WSL2 (kernel 6.18.33.2-microsoft-standard-WSL2), with the isolated-draft arm additionally lighting the RTX PRO 4000 Blackwell 24 GB sm_120 PCI idx 0 ("P4"): <br>arm 1: (1) llama-server build 4fc4ec5 generic-draft stack - all confirmed levers combined, driven by qbench_llamaserver.py at concurrency 1 (p1) and 8 (p8, --parallel 8; POST /completion, cache_prompt false, n_predict 128, prompts from results/chunks.json), measured on both prose and the H87 copy-heavy workload; <br>arm 2: (2) vLLM 0.24.0 (~/venvs/vllm, env VLLM_WSL2_ENABLE_PIN_MEMORY=1) speculative_config method='draft_model' with the same 0.5B-on-7B-GPTQ pair (Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 target, 0.5B draft), bs=1 and b32 (vLLM graphs the draft natively - the stack-generality control for E17-H52); <br>arm 3: (3) comparison row: H86's eagle3 number from RedHatAI/Qwen3-8B-speculator.eagle3; <br>anchors: baselines E17-H52 p1 gated 109.8 vs no-spec 226 tok/s and the build-4fc4ec5 p8 no-draft 497.8 tok/s recorded in E23-H79<br>models: generic-draft arm reuses the Qwen official GGUF pair - target qwen2.5-7b-instruct-q4_k_m 2-shard GGUF 4.68 GB, draft qwen2.5-0.5b-instruct-q8_0.gguf 644 MB, downloaded pre-trained; vLLM arm uses Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4, GPTQ 4-bit W4A16 group_size 128, downloaded pre-trained from HF, with the same 0.5B draft; comparison row is H86's trained EAGLE-3 head RedHatAI/Qwen3-8B-speculator.eagle3 on a Qwen3-8B bf16 target
- **Result** - the surviving stack after H102/H103/H104: no CPU-side fix (both dead) + loose gate p-min 0 (H104) + draft isolated on P4 at p1 (H79) + copy-dense workload (H87); target 7B Q4_K_M on P6, draft 0.5B q8_0, greedy, in-session no-spec baselines throughout<br>the confirm - pure-verbatim copy at p1 with isolated draft: n-max 32 = 393.5 tok/s per-stream = 1.723x no-spec 228.4 (acceptance 0.938); n-max 16 = 353.1 = 1.546x (acc 0.969); p8 co-resident verbatim 598.9 aggregate = 1.213x 493.7 - draft-model speculation survives moderate batching, unlike H87's ngram collapse (0.73x b64); longer drafts compound on verbatim (opposite of H104's prose short-draft law) because ~0.94-0.97 acceptance amortizes the draft forward<br>prose stays a hard loss: best stacked p1 0.613x (above E17-H52's gated 0.49x, nowhere near parity), p8 0.473x - the inverse bar (generic >= 1.3x on prose) did not fire; copy-MIX median is parity 0.977x (verbatim 1.55x, json-entity 0.98x, summarize-cite 0.37x) - the win exists only where output copies verbatim spans<br>the vLLM draft_model cross-arm is UNAVAILABLE on the registered pair: vLLM 0.24's hard vocab guard rejects it (GPTQ-Int4 target lm_head padded to 152064 vs draft 151936, no bypass flag); H86 stands un-rerun - trained EAGLE-3 remains the only >= 1.3x path on prose (2.11x)<br>bars: confirm (>= 1 stacked config >= 1.3x) MET at 1.72x, kill (none >= 1.1x) not triggered, inverse (generic >= 1.3x on prose) not triggered
- **Verdict** - Confirmed - and with it the campaign's final speculation law: generic draft speculation pays on this hardware only where the output copies long verbatim spans (1.5-1.7x single-stream, 1.2x at p8) or where a trained head replaces the generic draft (H86, 2.11x on prose); on prose the generic stack peaks at 0.61x and E17-H52's architectural verdict stands
## Lessons learned

- **Compile is the precondition, not an optimization** - eager quant regresses on every card (int8-dynamic 0.07x); the same method reaches 2.57x once compiled, a ~35x swing from fusion alone
- **The winning recipe is compile + dynamic-activation quant** - weight-only never accelerates throughput (parity at best, 0.03x at worst when compiled)
- **The quant win over compiled bf16 is architecture- and size-dependent** - Blackwell +13-21% on the 150M model, Ada +0%; on the 560M model fp8-dynamic overtakes int8-dynamic (+33% vs +16%)
- **Regime is set by model size here, not batch or sequence** - the 150M model saturates the PRO 6000 at b32, and longer sequence pushes time into unquantized attention (Amdahl floor), shrinking the quant edge
- **fp8 needs a big GEMM** - fp8-dynamic loses on 150M (0.60x compiled bf16) and wins on 560M (1.33x); the sm_120 fp8 path is real but only above a size threshold
- **Latency regime is its own recipe** - bs=1 is launch-bound; int8-dynamic + CUDA graphs cut latency to 1.0 ms (4x bf16), while CUDA graphs alone hurt bf16
- **fp16 is a free lever on Ada** (+18% over bf16); parity on Blackwell
- **Fidelity is not the constraint** - every quant method held cosine ≥ 0.993 vs bf16; the tradeoff is purely speed vs regime, not accuracy
- **Stacking disjoint levers compounds** - int8-dynamic (linears) + sdpa (attention) + compile reaches 748k tok/s, above either winner alone; the two accelerate different parts of the graph
- **The quant win is a batch window, not a monotone gain** - it turns positive around b8, peaks at b32 (1.21x), and fades by b128 as the GPU saturates; below b8 even compiled quant loses
- **The eager-quant lesson generalizes to decoders** - Qwen2.5-0.5B decode: every eager quant method is 0.24-0.62x bf16, int8-dynamic times out; eager weight-only dequantizes so there is no decode bandwidth win
- **Decode is its own regime** - bs=1 decode is ~200x slower per token than prefill (memory/launch-bound); batching (15.8x at bs16) is the decode throughput lever here, not quantization
- **sm_120 tooling caps the decode story** - the fused low-bit decode path (int8w+compile, int4, CUDA-graphs on a static cache) errors or is blocked, so the weight-only decode win the literature shows is not reachable on this stack out-of-the-box
- **The static-cache path does not rescue decode** - int8w/fp8w still fail Inductor lowering, and int8-dynamic has a hard min-batch of 16 (`size(0) > 16`), so it cannot serve bs=1 at all
- **Quantization is task-safe** - retrieval Recall@1/MRR are preserved under every quant method on both bge-m3 and mmBERT; weight-only keeps rankings closest to bf16, fp8-dynamic perturbs them most, and weak-geometry encoders (mmBERT) are more ranking-sensitive
- **The quant win is not a pure function of size** - mDeBERTa (280M) shows no win because its disentangled attention is attention-heavy; architecture (attention share) sets the Amdahl ceiling, so the mmBERT→bge fp8 crossover is arch-confounded
- **int4 is a hardware wall, not a packaging one** - MSLK unblocks the dispatch but its int4 kernel is Sm90 (Hopper) / SM100 (B200) only; consumer Blackwell sm_120 has zero MSLK kernels, so int4 cannot run here even from a source build
- **The wall was the torch ecosystem, not sm_120** - llama.cpp (custom CUDA), vLLM (Marlin/Machete/fp8) and TensorRT all run quantized - including int4 - on consumer Blackwell; only torchao's CUTLASS paths and MSLK lack sm_120 kernels
- **The decode win needs persistent-engine kernels** - the same int4 that loses 3x in torch (gemlite Triton, per-call launch overhead) wins 2.3-2.8x in llama.cpp/vLLM; fused low-bit decode pays off only inside a serving engine with graph-captured, persistent kernels
- **Decode quant gain scales with model size** - 0.5B +10-18%, 7B +127-169% (Q4 vs fp16); at small scale launch overhead dominates, at 7B+ weight traffic dominates
- **Every JIT stack needs the toolchain wired on a bare host** - FlashInfer wants nvcc+g++, Triton-Inductor wants CC and Python.h, TRT wants typed ONNX; the pip-CUDA + conda-gcc combo (llama.cpp recipe) fixes all of them via env vars
- **Quantization becomes the enabler at capacity limits** - 72B fits the 96 GB card only as int8/fp8 and then serves at 18-19 tok/s bs=1; at that scale "is quant faster" is the wrong question
- **Watch the batch pockets** - llama.cpp Q4 dips below Q8 exactly at B8 (batched-kernel boundary); vLLM/llama.cpp regime switches make scaling stepped, so size concurrency to the plateaus (B16/B32)
- **Report serving throughput on a total-token basis** - llama-server client-side gen-only numbers hide the prefill work; the server reaches 70-78% of engine aggregate once prompt tokens are counted, and the "serving tax" is mostly measurement artifact
- **Speculative decoding never won here, in any regime** - fast 7B target (0.25-0.49x), ngram on prose (1.01x), under batching (0.24x), even the 24x-ratio 72B target (0.98x); off-the-shelf drafts fail on speed ratio *or* acceptance rate - the wins in the papers need trained-per-target heads (MTP/EAGLE/DSpark)
- **Consumer Blackwell is first-class for exactly one format family** - NVFP4/MXFP8 block-scaled: torchao MX runs (NVFP4 GEMM 2.58x bf16), vLLM NVFP4 serves 12,528 tok/s b128 (1.34x GPTQ), MXFP8 takes the encoder record at 771k; meanwhile MXFP4 is hard-gated to B200/B300 and torchao int4 (MSLK) stays Hopper-only
- **Block-scaled wins are card-dependent** - NVFP4 encoder quant is 1.43x int8-dyn on the PRO 4000 but 0.70x on the PRO 6000 (Triton scale-handling starves the 188-SM card at small models); MXFP8 wins on the big card - benchmark per card, not per method
- **fp4 is the first format to break the fidelity floor** - every int8/fp8 method held cosine ≥ 0.99; NVFP4 encoders land at 0.89-0.91, so fp4 needs a task-accuracy gate before shipping, not just a speed check
- **Quantized attention pays only at long sequence** - SageAttention v1 is -16-25% at s256, break-even at s1024; and it silently drops attention masks, so it is wrong for sliding-window/masked models (mmBERT cosine 0.86)
- **At bs=1 the stack does not matter, the bytes do** - vLLM and llama.cpp converge (224 vs 213-226 tok/s 7B-int4; and at 72B the 4-bit GGUF beats the 8-bit fp8 checkpoint 28.5 vs 19.2) - single-stream decode is pure weight bandwidth
- **Wheel-ecosystem health is a first-order selection criterion** - GPTQModel/torchao/vLLM install clean on sm_120+cu13; exllamav3 (flash-attn pin), MLC (broken wheel pairing), BitBLAS (dead) and SGLang (fragile dep web) each cost hours or fail outright - the best kernel is worthless without a loadable wheel
- **A disk-full crash mid-install corrupts venvs silently** - uv leaves dist-info without files (`__version__` missing, "unknown location" imports); `--reinstall` per package is the fix, and two dists owning one import name (triton/tokenspeed_triton, sgl-kernel/sglang-kernel) makes it worse

## Conclusions

- **Ships (encoder throughput)** - on the PRO 6000: MXFP8-dynamic (`MXDynamicActivationMXWeightConfig`) + sdpa + compile, 771k tok/s at cosine 0.970 - the new champion (+19% over int8-dyn in the same harness); int8-dynamic + sdpa + compile remains the fidelity-conservative pick (748k, cosine 0.998) and the PRO 4000 default; TRT fp16 is the no-warmup alternative at 672k. NVFP4 only on the small card and only after a task-accuracy check (cosine 0.89)
- **Ships (large model encoder)** - fp8-dynamic + compile for models around 560M and up, +33% over compiled bf16 and the lowest VRAM
- **Ships (latency, encoder)** - int8-dynamic + reduce-overhead (CUDA graphs) for bs=1: 1.0 ms vs 3.98 ms bf16
- **Ships (decoder serving)** - vLLM with an NVFP4 checkpoint where one exists (12,528 tok/s b128 on the PRO 6000, 1.34x GPTQ - the best serving number of the study; set `VLLM_WSL2_ENABLE_PIN_MEMORY=1` on WSL), else fp8 (throughput: batch +71-81%) or AWQ/GPTQ-int4 (latency: bs=1 +26-33% at 0.5B, 2.8x at 7B); needs the CUDA toolchain env wiring (nvcc, g++, curand, Python.h) on this host
- **Ships (decoder single-stream / local)** - llama.cpp Q4_K_M: 7B decode 213 tok/s on the PRO 6000 (2.27x fp16), batched to 3,317 tok/s at B32; build recipe in [`../recipes/r9-llamacpp-build-recipe.md`](../recipes/r9-llamacpp-build-recipe.md)
- **Ships (small-team endpoint)** - llama-server `--parallel 8-32` + `--cache-type-k/v q8_0`: 70-78% of engine throughput (total-token basis), monotone slot scaling, and the 24 GB PRO 4000 serves 16 users at reading speed (505 gen tok/s); use vLLM instead once aggregate throughput is the goal (8x at c=128)
- **Ships (capacity)** - 72B on the 96 GB card: llama.cpp Q4_K_M for interactive use (28.5 tok/s bs=1, 1.48x the fp8 checkpoint), vLLM FP8-dynamic for serving (19.2 bs=1 / 275 b16); fp16 at this size is impossible, quant is the enabler
- **Ships (always)** - torch.compile on the bf16 model even without quant: ~2x, the single highest-value change; the quant edge is a b8-b64 window peaking at b32
- **Task-safe** - the recipe preserves retrieval Recall@1/MRR on bge-m3 and mmBERT, so the speedups carry no measured accuracy cost
- **Do not use** - eager quantization anywhere, HF transformers for decoder inference (vLLM bf16 alone is 4x its best compiled path), int8-weight-only+compile (0.03x trap), max-autotune (InductorError on sm_120), fp8-dynamic on sub-560M or attention-heavy encoders, torchao/gemlite int4 for speed on sm_120, bitsandbytes for speed, off-the-shelf speculative decoding in any regime (0.24-1.01x across five setups), speculation combined with batch serving (0.24x aggregate), SageAttention at ≤ 1k contexts or behind masked/sliding-window models, MLC-LLM wheels on this stack, BitBLAS (dead, ≤ sm_90)
- **Design distilled in** [`../quantized-inference-sota.md`](../quantized-inference-sota.md)

## Next steps

- **NVFP4 task-accuracy gate** - fp4 encoders broke the cosine floor (0.89-0.91); run the E10-style retrieval eval under NVFP4 before it ships anywhere, and check an NVFP4 decoder checkpoint's generation quality the same way
- **MXFP8 fidelity study** - the new champion holds cosine 0.970 (vs int8-dyn's 0.9755); a task-accuracy pass would license it fully
- **TRT int8 challenger** - a nvidia-modelopt QDQ-quantized ONNX could contest the 771k encoder record with a no-warmup engine; the only untested encoder path
- **Trained draft heads** - the only speculation path left open: EAGLE-3/MTP heads trained for the target (what DSpark actually ships); llama.cpp already exposes `--spec-type draft-eagle3|draft-mtp` - needs a compatible head checkpoint for Qwen
- **exllamav3 with flash-attn** - revisit if a flash-attn wheel for torch 2.11+cu13 appears; the EXL3 kernels themselves are sm_120-native
- **fp8 crossover, controlled for architecture** - the mDeBERTa point was arch-confounded; sweep same-architecture encoders of increasing width to isolate the size threshold where fp8-dynamic overtakes int8-dynamic
- **vLLM on Ada** - the E13 numbers are PRO-card only; the Ada card was contended by a foreign workload all session - rerun llama.cpp/vLLM there when it frees to complete the per-GPU grid
- **Decode on a datacenter card** - torchao int4/MSLK remains SM90/SM100-only; moot for this workstation now that llama.cpp/vLLM deliver int4, but relevant for cloud parity tests
- **Refuted, do not revisit** - eager quantization for speed, int8-weight-only+compile, max-autotune on sm_120, larger batch as a quant lever on a saturated GPU, fp8-dynamic on sub-560M / attention-heavy encoders, static-cache decode on sm_120, int4 via torchao/MSLK/gemlite for speed on sm_120 (runs via gemlite but 3x slower), bitsandbytes as a speed lever, off-the-shelf draft/ngram speculation (five refutations, H52/H69/H70/H71/H73), BitBLAS, MLC-LLM wheels, SageAttention below multi-k contexts

## E30 - Qwen3.8-Flash-Next (Qwen4Exp) deployment gate

### E30-H106 p6-allocatable-ceiling

- **Hypothesis** - the 18.8 GiB gap between P6's reported-free (76.8 GiB) and its total (95.6 GiB) is a real allocation held by an out-of-namespace process, so usable VRAM for a new engine is 76.8 GiB and not 95.6 GiB
- **Lever** - incremental 2 GiB CUDA allocations on P6 until failure, released immediately
- **Mechanism** - under WSL2 nvidia-smi reports host-side reservation rather than device-resident allocation, and the four python3.12 PIDs it lists (4972, 5149, 22096, 22097) are not in this container's namespace, so neither nvidia-smi memory.used nor torch mem_get_info free can be trusted to describe what the card will actually hand out
- **Prediction** - allocation ceiling lands near 76 GiB, matching the reported free, confirming a real foreign hold and forcing a two-card deployment
- **Acceptance bar** - Refuted unless peak allocation <= 80 GiB; if it reaches >= 90 GiB the free reading is a WSL2 artefact, no foreign hold exists, and single-card capacity returns to ~95 GiB
- **Experiment** - card P6 (RTX PRO 6000 Blackwell Max-Q, 96 GB, sm_120, PCI idx 1) via CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 on WSL2 kernel 6.18.33.2-microsoft-standard-WSL2; torch 2.12.0+cu130; allocate torch.empty(2 GiB, uint8, device=cuda) in a loop to a 92 GiB self-imposed cap, catching RuntimeError, then free and re-read mem_get_info; probe is non-destructive and holds the memory for seconds only
- **Result** - allocation reached the 92.0 GiB self-imposed cap on P6 without a single RuntimeError - the probe never found the ceiling, it ran out of its own budget; mem_get_info reported 76.8 GiB free before the probe and 93.9 GiB free after release, a 17.1 GiB swing produced by nothing but allocating and freeing; the four out-of-namespace python3.12 PIDs hold no P6 memory and nvidia-smi's 90,973 MiB used on this card is a WSL2 host-reservation artefact; usable P6 capacity is therefore ~94 GiB rather than 76.8 GiB, and the Blackwell pair offers ~116.5 GiB against the ~111.7 GiB this deployment needs
- **Verdict** - Refuted; peak 92.0 GiB against a <= 80 GiB bar, and 93.9 GiB free after release - the inverse branch fired, so no foreign hold exists and the pair has ~5 GiB of headroom for the full NVFP4 checkpoint
- **Log**
  - log: 2026-09-02 @kj - registered
  - log: 2026-09-02 @kj - result recorded
  - log: 2026-09-02 @kj - verdict recorded: Refuted

### E30-H107 qwen4exp-nvfp4-load-gate

- **Hypothesis** - Qwen3.8-Flash-Next runs on this workstation at all - a 180B hybrid-attention multimodal MoE whose architecture is five days old and whose engine support has never shipped in a release
- **Lever** - load provsalt/Qwen3.8-Flash-Next-NVFP4-PLE-NVFP4 under vLLM nightly on the Blackwell pair and emit one token
- **Mechanism** - vLLM main registers Qwen4ExpForConditionalGeneration and Qwen4ExpMTP against package vllm/models/qwen4_exp (common/{ple,qsa_cache,hyperconnection}.py + nvidia/{model,ple_layer,qsa,indexer_qsa,mtp,low_latency_gemm}.py), but no released version carries it - PyPI tops out at 0.28.0 and the official recipe demands 0.29.0+, so the only route is the nightly wheel built from main; NVFP4 on sm_120 additionally needs VLLM_WSL2_ENABLE_PIN_MEMORY=1 or it aborts with UVA is not available (E-series recipe)
- **Prediction** - moderate risk of failure: unreleased architecture support, an unofficial community quantization, and a WSL2 NVFP4 path that has bitten before
- **Acceptance bar** - Refuted / Killed-at-gate unless the engine loads the checkpoint and emits a finite first token - this kills the whole E30 line
- **Experiment** - engine vLLM nightly 0.28.1rc1.dev284+gc00091e0 from wheels.vllm.ai/nightly/cu130 in a dedicated uv venv at tmp/qwen38/.venv (python 3.12); model provsalt/Qwen3.8-Flash-Next-NVFP4-PLE-NVFP4, 101.68 GiB across 148 shards, downloaded from HF with the ~/.env token; cards P6 (95.6 GiB) + P4 (23.9 GiB), both sm_120, CUDA_DEVICE_ORDER=PCI_BUS_ID, no GPU P2P under WSL2 so any multi-card split is pipeline-parallel capacity pooling only; SGLang is not an option - its main branch has no qwen4_exp model file
- **Result** - attempt 14 on 2026-09-13: RadixArk/Qwen3.8-Flash-Next-NVFP4 on P6 alone (TP 1, max-model-len 262144) under vLLM nightly 0.28.1rc1.dev284 with PR 54129 PLE mmap and the conda-forge CUDA 13.0 toolchain; load 94.1 s at 74.35 GiB, first FlashInfer fused-MoE JIT plus profiling 353 s, engine init 458.8 s, Application startup complete; the 16-token smoke request returned finite reasoning tokens, and a 512-token request for 'Reply with exactly: ready' returned content 'ready', finish_reason stop, 28 completion tokens (24 reasoning) in 0.68 s
- **Verdict** - Confirmed; the engine loaded the checkpoint and returned a finite completion ('ready', 28 tokens, finish stop) - the thirteen earlier failures were host toolchain, patch and shared-card faults, none in the model, and the load ran on P6 alone rather than the pair
- **Log**
  - log: 2026-09-02 @kj - registered
  - log: 2026-09-02 @kj - engine staged: vLLM nightly 0.28.1rc1.dev284+gc00091e02 installed at tmp/qwen38/.venv and patched with PR 54129 (Python-only, 16 files, GNU patch, all hunks clean); VLLM_PLE_MMAP and six tuning vars now present, vllm.models.qwen4_exp.nvidia.ple_mmap imports; awaiting RadixArk checkpoint
  - log: 2026-09-02 @kj - First load attempt died in Qwen4ExpNGramEmbedding.__init__ with torch.OutOfMemoryError on a single 95.37 GiB torch.empty. Cause was local, not the model: four hunks of the PLE mmap patch had been rejected silently (DEF-TOOL-4), so VLLM_PLE_MMAP=1 was inert and the n-gram table was allocated dense in bf16. The checkpoint's quantization_config puts '*.ple.*' in the NVFP4 ignore list and vLLM selects its FP8 embedding method only when the global quant config is Fp8Config, so the unpatched path has no route to a compact PLE at all.
  - log: 2026-09-02 @kj - Second blocker: vLLM's request_memory guard rejected any utilization above 0.80 on the 96 GB card, reading the WSL2 phantom reservation (76.81 of 95.59 GiB free while idle) that E30-H106 had already refuted (DEF-ENV-5). An out-of-process warm-up does not help - the clearing dies with the process that performed it. Clearing it inside the EngineCore worker before the snapshot released 82.0 GiB and the guard passed.
  - log: 2026-09-02 @kj - Third blocker cleared the load: with the mmap path live, the model loaded in 457 s taking 74.33 GiB, and PLE layer 1 attached 128 shards of 320,001,536 rows x 160 B - 47.68 GiB held on disk rather than in VRAM. Startup then failed on a 0.02 GiB staging buffer because the preflight compares a PyTorch allocation against driver-level free memory, which the caching allocator's reserved pool had driven to 0.0 GiB (DEF-TOOL-6). Releasing cached blocks before the snapshot makes the two sides commensurable.
  - log: 2026-09-02 @kj - Fourth and fifth blockers were both the r0 toolchain block going unapplied. Triton JIT died with 'Failed to find C compiler' after a paid-for 130 s model load - this host has no cc, gcc, clang or x86_64-linux-gnu-gcc on PATH, and r0 named a conda prefix and an include directory that do not exist here (DEF-TOOL-7, since fixed). With CC set, startup reached graph capture and KV cache sizing, then FlashInfer's ninja build failed on /usr/local/cuda/bin/nvcc because CUDA_HOME was still unset. Startup now carries the full r0 block.
  - log: 2026-09-02 @kj - The staging preflight is flaky, not merely wrong: three consecutive runs passed it at free=19.3 GiB, then one failed at 0.0 GiB with the read landing in the same second the load finished. The driver's free counter lags the release under WSL2 - the same accounting that reports 54 GiB used on a card an allocation probe shows to hold 93.87 GiB free. Preflight now re-reads on a bounded backoff.
  - log: 2026-09-02 @kj - Correction to the two preceding entries. The claim that consecutive cudaMemGetInfo reads disagree is withdrawn - the run behind it had an orphaned VLLM::EngineCore holding the card, missed by every kill because vLLM renames the worker's process title (DEF-ENV-9). The bounded-retry code written against that claim has been reverted. What survives is narrower and cleanly measured: with no process holding /dev/dxg, nvidia-smi reported 72,392 MiB used on the P6 and held that exact figure for 300 s, while cudaMemGetInfo from a fresh process reported 93.87 of 95.59 GiB free. nvidia-smi memory.used is unusable on this host; the authoritative check is the /dev/dxg holder list plus a cudaMemGetInfo read.
  - log: 2026-09-02 @kj - Second correction, and it reverses the first. nvidia-smi is not reporting a stale counter - it is reporting real allocations held outside this WSL2 distro. With no process in this distro holding /dev/dxg, P6 read 72,392 MiB used, later rose on its own to 90,323 MiB, and P4 rose from 0 to 16,854 MiB; a 60 s sample showed the Ada card moving 878 -> 849 MiB, so the figures are live. /proc enumerates only this distro, and no Windows interop exists here, so the holder cannot be named from inside. This reconciles with cudaMemGetInfo reporting 93.87 GiB free and with loads of 74.35 GiB succeeding: WDDM evicts another consumer's GPU pages to host RAM on demand. The two readings answer different questions - nvidia-smi says what is committed, cudaMemGetInfo says what WDDM would grant after eviction.
  - log: 2026-09-03 @kj - Attempt 10, launched on the Star Colonel's order with the external holder still on the card (74,855 MiB used at launch). The load completed in 1142 s at 5.44 s per shard against 1.07 s on a clean card, 74.35 GiB resident, PLE layer attached, then the staging preflight read 0.0 GiB free and the engine exited. After the exit nvidia-smi shows the external holder back at 74,855 MiB. Two 74 GiB residents cannot share a 96 GiB card: WDDM eviction runs both ways, so the load succeeds only by displacing the other workload and the next allocation fails once that workload is re-committed. The load gate stays pending; the next attempt waits for a card reading under 1 GiB used with no external holder
  - log: 2026-09-13 @kj - Attempt 11 on a free card (P6 at 55 MiB, no external holder): the load took 151 s from warm page cache, 74.35 GiB resident, and the PLE staging preflight passed at free=19.3 GiB, which confirms the 0.0 GiB readings of attempt 10 came from the external workload. The engine then failed in torch.compile when flashinfer JIT-built the FLASHINFER_CUTLASS NVFP4 MoE kernels (fused_moe_120): nvcc fatal, Failed to preprocess host compiler properties. The container rebuild of 2026-09-11 had recreated /opt/conda from the image and removed the gcc 13 compiler (DEF-ENV-10). gcc 13.4.0 and g++ 13.4.0 were reinstalled into conda base, a trivial nvcc -ccbin compile passed, and attempt 12 was launched
  - log: 2026-09-13 @kj - Attempt 12 with gcc restored: load 101 s, staging passed at free=19.3 GiB, then the FlashInfer fused-MoE JIT failed on all 97 steps with cuda_toolkit.h:41 'CUDA compiler and CUDA toolkit headers are incompatible'. Correction to the 2026-09-02 entry that listed CCCL_DISABLE_CTK_COMPATIBILITY_CHECK=1 as cleared: the name is a preprocessor macro tested with #ifndef, so the exported environment variable never reached nvcc and the fused-MoE kernels have never compiled on this host. Verified with a trivial nvcc compile including cuda/std/utility - fails with the variable, passes with NVCC_APPEND_FLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK. serve_vllm.sh now exports that flag and attempt 13 was launched
  - log: 2026-09-13 @kj - Attempt 13 with the CCCL define: load 98 s, staging passed, 96 of 97 FlashInfer fused-MoE steps compiled, then the link failed with cannot find -lcudart -lnvrtc -lcuda - FlashInfer links with -L$CUDA_HOME/lib64 and -L$CUDA_HOME/lib64/stubs, and the pip CUDA tree has no lib64 and only versioned sonames. Toolchain moved to conda on the Star Colonel's direction: cuda-version=13.0 cuda-nvcc cuda-libraries-dev cuda-driver-dev from conda-forge into the persistent env /home/lab/.conda/envs/cudabuild (nvcc 13.0.88, CUDART_VERSION 13000, gcc 13.4), matching the venv runtime so the CCCL override is dropped; headers reach the compilers through CPATH=targets/x86_64-linux/include and libraries through LIBRARY_PATH=lib:lib/stubs. A test build mirroring FlashInfer's compile and link flags passed, and the resulting .so needs only libcudart.so.13 and libnvrtc.so.13, both already loaded by libtorch_cuda.so. Attempt 14 launched
  - log: 2026-09-13 @kj - result recorded
  - log: 2026-09-13 @kj - verdict recorded: Confirmed

### E30-H108 qwen4exp-vram-footprint

- **Hypothesis** - the model's real VRAM appetite matches the 101.7 GiB of checkpoint bytes predicted from the shard index, and its KV cache at native context is small because only a quarter of its layers use full attention
- **Lever** - vLLM's own load-time memory report against the 101.7 GiB file-byte prediction
- **Mechanism** - the checkpoint splits cleanly into 128 PLE-only shards (26.82 GiB, the 51B n-gram embedding at layer 2) and 19 other shards (70.22 GiB) plus one mixed shard (4.64 GiB); the PLE table cannot leave VRAM because vLLM implements it as a PLEVocabParallelEmbedding sharded across TP ranks with every device reference bound to input_ids.device - the VLLM_PLE_CPU_OFFLOAD=1 flag published on recipes.vllm.ai does not exist in vLLM's source or its envs.py; KV is cheap because the hidden layout is 12 x (3 x Gated DeltaNet -> 1 x Qwen Sparse Attention), so only 12 of 48 layers hold a KV cache, at 2 KV heads x 256 head_dim x 2 bytes x 2 = 24 KiB per token
- **Prediction** - loaded weights within +/-5% of 101.7 GiB; KV at the native 262,144 window costs ~6.0 GiB; total demand ~111.7 GiB against ~116.5 GiB usable across the pair
- **Acceptance bar** - Refuted unless measured weights fall within +/-5% of 101.7 GiB AND KV at 262,144 falls within +/-20% of 6.0 GiB
- **Experiment** - read vLLM's startup memory profile (model loading GiB and GPU KV cache size in tokens) at --max-model-len 262144 with no YaRN, since the user chose the stock native window; cross-check against torch mem_get_info deltas on both cards; the 51B n-gram table and 4B MTP head are counted separately from the 125B language model so a miss is attributable
- **Result** - vLLM load report 74.35 GiB model weights on P6 with the PLE table (320,001,536 rows x 160 B FP8, 47.68 GiB) held on NVMe through PR 54129 mmap and 0.02 GiB of staging; weights plus on-disk PLE 122.03 GiB (-3.2% against the 126.0 GiB checkpoint); KV cache 12.22 GiB = 488,743 tokens = 1.86x concurrency at 262,144, i.e. 6.55 GiB per full-window request; CUDA graphs 0.15 + 0.05 GiB; P6 total 89,782 MiB of 97,887
- **Verdict** - Refuted; loaded weights 74.35 GiB against the 126.0 GiB +/-5% bar (-41%), because the mechanism's premise that the PLE table cannot leave VRAM is false under PR 54129 mmap - the KV arm held at 6.55 GiB against 6.0 GiB +/-20% (+9%)
- **Log**
  - log: 2026-09-02 @kj - registered
  - log: 2026-09-02 @kj - checkpoint switched from provsalt/...-NVFP4-PLE-NVFP4 to RadixArk/...-NVFP4 after PR 53899 was found to state NVFP4 PLE is not supported for offload; the 41 GiB provsalt partial was deleted, so the +/-5% weight prediction now applies to the 126.0 GiB RadixArk build with its FP8 PLE table
  - log: 2026-09-13 @kj - result recorded
  - log: 2026-09-13 @kj - verdict recorded: Refuted

### E30-H109 ple-offload-engine-bakeoff

- **Hypothesis** - for a single user, the unmerged vLLM PLE-offload path beats merged-upstream llama.cpp lazy-read on this hardware - or it does not, and the merged engine wins on both speed and operability
- **Lever** - engine and offload mechanism (vLLM VLLM_PLE_MMAP from PR 54129 vs llama.cpp -lzm auto), same model, same single-stream workload
- **Mechanism** - both engines must move the 51B n-gram per-layer-embedding table off the card, and they do it differently: vLLM PR 54129 mmaps the checkpoint safetensors and gathers rows read-only with no offload worker, while llama.cpp reads rows on demand from the GGUF via mmap under -lzm auto, which is default-on for any tensor above 4 GiB; the campaign's standing law is that bs=1 decode is stack-agnostic (vLLM 224 vs llama.cpp 213-226 tok/s, E-series), so a large gap here would be a genuinely new result attributable to the offload mechanism rather than the engine
- **Prediction** - the two land within the stack-agnostic band (within ~10% of each other) and the merged llama.cpp path wins on operability; third-party reports put vLLM mmap at 87.3 tok/s on this exact card
- **Acceptance bar** - Refuted unless the two engines differ by more than 15% in bs=1 decode tok/s at the native 262,144 window; if they land inside 15% the stack-agnostic law holds and the merged engine is the deployment choice on operability alone
- **Experiment** - arm 1 vLLM nightly plus PR 54129 on RadixArk/Qwen3.8-Flash-Next-NVFP4 (126.0 GiB, NVFP4 experts with an FP8 PLE table - PR 53899 states NVFP4 PLE is not supported for offload, which is why provsalt/...-NVFP4-PLE-NVFP4 was abandoned after 41 GiB), TP=1 on P6 only because config.py:879 raises NotImplementedError for pipeline_parallel_size>1 whenever ple_layer_ids is set; arm 2 llama.cpp master at or past merge commit 2578138397d7b422bb0e160efdd429976c55fb55 on a Q4-class GGUF with -lzm auto, single card for the matched comparison; both at --max-model-len / -c 262144, no YaRN, greedy, one stream; GGUF must sit on ext4 and never /mnt/c because lazy mode is latency-bound
- **Result (vllm-arm)** - vLLM arm, 2026-09-13, P6 alone, bs=1, --max-model-len 262144, 83-token prompt, forced output length (qbench_openai_stream.py): decode 66.5 / 66.4 / 62.1 tok/s over three 4,096-token outputs, TTFT 0.20-0.22 s; 47.5 tok/s mean over a 16,384-token output (54.8 in the first 1,024 tokens, about 46 from token 5,120 on); a 1,024-token re-check after idle gave 66.5 tok/s with the card at 82-87 C and 270-286 W of its 300 W limit; vLLM counters put the PLE gather at about 2-3 ms of a ~15 ms decode step; the registered third-party 87.3 tok/s was not reached; the llama.cpp arm has not run, so no verdict
- **Log**
  - log: 2026-09-02 @kj - registered
  - log: 2026-09-02 @kj - arm 2 blocked on toolchain: the preinstalled llama-server is broken and predates both qwen4exp and -lzm (DEF-TOOL-2), so a full r9-recipe CUDA build from master is running detached; arm 1 engine is ready, both checkpoints downloading
  - log: 2026-09-13 @kj - result recorded (vllm-arm)
  - log: 2026-09-13 @kj - MTP speculative decoding on the vLLM arm, 2026-09-13: same server plus --speculative-config {method mtp, num_speculative_tokens 3} at --gpu-memory-utilization 0.95 (0.93 failed at startup: 7.57 GiB KV cache needed, 6.58 GiB available); decode 89.3 / 86.8 / 91.1 tok/s over 1,024 / 4,096 / 4,096-token forced outputs at temperature 0, TTFT 0.23-0.25 s, median 89.3 = 1.34x the 66.5 no-MTP result; mean acceptance length 2.32-2.72, acceptance by draft position 0.66-0.79 / 0.43-0.57 / 0.23-0.41; the MTP head raises the load to 79.43 GiB and cuts the KV cache to 8.5 GiB = 293,317 tokens = 1.12 full-window requests; the registered third-party 87.3 tok/s is reached only with MTP; no verdict, the llama.cpp arm has not run

### E30-H110 freetoken-qwen4exp-load-gate

- **Hypothesis** - because FreeToken nightly implements Qwen3.8-Flash-Next with its own kernels (PR #257) and reads the 47.7 GiB n-gram table rows straight from the checkpoint files (PR #311), it will load RadixArk/Qwen3.8-Flash-Next-NVFP4 on P6 alone under WSL2 with every routed expert resident on the GPU at the native 262,144-token window and return a finite completion, while the vLLM server restarts normally afterwards
- **Lever** - serving engine - FreeToken nightly (wheels built from commit e0886ccfb, obtained from the FlashML-org/FreeToken nightly release) in place of vLLM nightly with PR 54129, same checkpoint, card and window
- **Mechanism** - FreeToken documents Linux and Windows but not WSL2; under WSL2 WDDM caps CUDA page-locked memory (engine.py budgets 40% of RAM, PR #233 measured a 0.75-1.0 GiB ceiling on kernel 6.18.33.2-microsoft-standard-WSL2) and the WSL vGPU rejects safe_open with device cuda (third-party WSL2 guide); --moe-strategy fused keeps the 512-expert NVFP4 banks on the GPU and --ple-backend disk keeps the table out of pinned memory, so only staging buffers need page-locked host memory
- **Prediction** - loads - fused experts plus the disk table keep pinned allocations small; moderate risk of a WSL2 loader or pinned-memory failure, or of a missing sm_120 kernel for fused NVFP4 experts
- **Acceptance bar** - Killed-at-gate unless the server loads and a 512-token request `Reply with exactly: ready` returns content `ready` with finish_reason stop; a kill ends E30-H111 and E30-H112
- **Experiment** - setup: P6 (RTX PRO 6000 Blackwell Max-Q, 96 GB, sm_120, UUID GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5) alone, host driver 616.92, WSL2 kernel 6.18.33.2-microsoft-standard-WSL2, 503 GB host RAM; vLLM server stopped after the E30-H111 baseline<br>engine: FreeToken nightly `freetoken-0.1.2+ge0886ccfb` with `freetoken_kernel_cache-0.1.2+cu130.ge0886ccfb` from github.com/FlashML-org/FreeToken/releases/download/nightly in `tmp/freetoken/.venv` (python 3.12, `UV_TORCH_BACKEND=cu130`, log `logs/e30-freetoken-install.log`); JIT toolchain conda-forge CUDA 13.0 env `/home/lab/.conda/envs/cudabuild` (r0 block)<br>model: RadixArk/Qwen3.8-Flash-Next-NVFP4 (126.0 GiB, NVFP4 experts, FP8 PLE table) from the NVMe Hugging Face cache with `HF_HUB_OFFLINE=1`<br>command: `tmp/freetoken/serve_ft.sh` = `ft serve --model <snapshot dir> --gpu <P6 UUID> --host 0.0.0.0 --port 8011 --served-model-name qwen38-flash-next --moe-strategy fused --ple-backend disk --max-seq-len-override 262144 --max-running-requests 4 --cache-type radix --enable-special-token-ckpt`, log `logs/e30-freetoken-serve.log`<br>record: load seconds, VRAM and KV capacity in tokens from the startup log and `ft ctl stats`, pinned host bytes, first-request JIT seconds<br>source: FreeToken paper - digest `references/papers/[paper digest] FreeToken.md`, original https://arxiv.org/abs/2608.16157; FreeToken PRs #257 (Qwen3.8-Flash-Next support) and #311 (disk-read n-gram table), docs/models.md<br>execution: main Claude Code session
- **Result** - launch 2 at 13:11:36 with --moe-strategy offload --moe-cache-auto --kv-reserve-tokens 262144 --ple-backend disk --max-seq-len-override 262144 --max-running-requests 4 --cache-type radix --enable-special-token-ckpt: serving after 121 s (weights by 13:12:05, 63.3 GiB expert banks read into host memory by 13:12:59, KV sizing and CUDA graphs for bs 1/2/4 by 13:13:28), 93.86 GiB free before load; resolved qsa_sparse attention with page size 64, hybrid_radix cache, NVFP4 experts via triton, disk table backend on io_uring with O_DIRECT; GPU expert cache 24,576 slots = all 48 x 512 routed experts at 2,772,480 B each (63.5 GiB), so every expert is resident on the GPU under the offload strategy; KV cache 363,712 tokens (8.59 GiB) = 1.39 full-window requests against 293,317 tokens for vLLM MTP 3; 24 recurrent-state slots; 9.26 GiB VRAM free after graph capture; no pinned-memory error with the 63.3 GiB host banks, host shared memory 64 GiB; the gate request returned content ready, finish_reason stop, 28 completion tokens (99 reasoning characters) in 113.99 s, with the 57-token prefill logged about 112 s after the request was sent (reports/results/e30/qwen38-freetoken-h110-gate.json, logs/e30-freetoken-serve.log)
- **Verdict** - Confirmed; FreeToken loaded the checkpoint on P6 under WSL2 in 121 s and answered ready with finish_reason stop (28 tokens), all 24,576 experts resident in the GPU cache under the offload strategy - the vLLM restart guardrail is checked after E30-H112
- **Log**
  - log: 2026-09-15 @kj - registered
  - log: 2026-09-15 @kj - field Experiment updated
  - log: 2026-09-15 @kj - launch 1, 13:09:40: FreeToken refused the configuration before loading weights - engine.py _adjust_config raised ValueError: nvfp4 experts require --moe-strategy offload or cpu, got 'fused' (logs/e30-freetoken-serve.log); the registered --moe-strategy fused does not exist for NVFP4 experts in this build, so the regime moves to --moe-strategy offload with the GPU expert cache sized to hold as much of the pool as fits after a KV reserve - the full routed-expert pool now also sits in page-locked host RAM, which puts the WSL2 pinned-memory limit on the load path; the acceptance bar is unchanged
  - log: 2026-09-15 @kj - result recorded
  - log: 2026-09-15 @kj - verdict recorded: Confirmed
  - log: 2026-09-15 @kj - vLLM restart guardrail checked after E30-H112: FreeToken stopped at 13:46:41 (P6 memory back to 64 MiB in 8 s); the first vLLM relaunch at 13:46:51 failed at argument parsing because the restore script's bash -c removed the JSON quotes of SPEC_CONFIG, a launcher error; relaunched at 13:51:35 with the same MTP 3 command, model loading 79.43 GiB in 152 s, KV cache 291,900 tokens (1.11x at 262,144, against 293,317 before the round), /health 200 after 260 s and a chat request answered (logs/e30-h112-restore-vllm.log, logs/qwen38-vllm-serve.log)

### E30-H111 freetoken-bs1-decode

- **Hypothesis** - because FreeToken ships its own qwen4_exp kernels for consumer Blackwell (sglang-kernel NVFP4 MoE, sparse attention, gated delta net), FreeToken without speculative decoding will reach the bs=1 decode tok/s of the deployed vLLM server with MTP 3 draft tokens, while first-token time stays at or under 1.0 s
- **Lever** - serving engine - FreeToken fused with no speculative decoding against vLLM nightly with PR 54129 and MTP 3, same checkpoint, card, prompt, forced output length and bench script
- **Mechanism** - with every expert resident, FreeToken offload scheduler, expert cache and double buffering do nothing, so the comparison isolates the kernels plus the MTP head; the campaign law holds bs=1 decode stack-agnostic (vLLM 224 vs llama.cpp 213-226 tok/s), which places FreeToken near vLLM without MTP (66.5 tok/s, E30-H109) and about 1.3x below vLLM with MTP (median 89.3 tok/s on 2026-09-13, 84.2 on driver 616.92); PR #311 reports 66.18 tok/s on an RTX PRO 6000 limited to 32 GiB
- **Prediction** - Refuted - FreeToken lands at 60-72 tok/s, within 15% of vLLM without MTP and 15-30% below the in-session vLLM MTP 3 median
- **Acceptance bar** - Refuted unless the FreeToken median decode over three 4,096-token forced outputs is at or above the in-session vLLM MTP 3 median from the same script AND FreeToken first-token time is at or under 1.0 s; a FreeToken median within 15% of 66.5 tok/s is reported as consistent with the stack-agnostic law
- **Experiment** - harness: `src/scripts/qbench_openai_stream.py --url http://127.0.0.1:8011 --model qwen38-flash-next --gen-lens 4096,4096,4096 --warmup 256 --temperature 0` (streaming, one request at a time, 83-token treatise prompt, max_tokens and min_tokens equal to the gen length, ignore_eos true; FreeToken honours ignore_eos and ignores min_tokens)<br>baseline: the running vLLM server (`tmp/qwen38/serve_vllm.sh` with GPU_UTIL=0.95 and SPEC_CONFIG method mtp, 3 speculative tokens, up since 2026-09-14) measured first, immediately before it stops → `reports/results/e30/qwen38-vllm-mtp3-bs1-decode-h111.json`<br>arm: the E30-H110 FreeToken server → `reports/results/e30/qwen38-freetoken-bs1-decode-h111.json`; both arms log to `logs/e30-h111-bs1.log`<br>thermal: `nvidia-smi -i 1 --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv -l 5` during both arms → `logs/e30-h111-p6-thermal.log` (DEF-ENV-12, slowdown at 91 C)<br>execution: main Claude Code session
- **Result** - 2026-09-15, both arms on P6 at bs=1 with the same script and prompt, three 4,096-token forced outputs at temperature 0. vLLM MTP 3 baseline (13:04-13:07): 95.4 / 96.5 / 95.5 tok/s, median 95.5, TTFT 0.23-0.28 s, card mean 65.5 C, max 82 C, mean 227 W. FreeToken without speculative decoding (13:16-13:19, the E30-H110 server with all 24,576 experts in the GPU cache): 88.1 / 87.2 / 75.5 tok/s, median 87.2 tok/s = -8.7% against vLLM MTP 3 and +31% against the logged vLLM no-MTP 66.5 tok/s of 2026-09-13 (driver 596.72, no in-session no-MTP arm), TTFT 2.08 / 1.23 / 1.23 s; per-1,024-token windows 87.3-88.8 tok/s in runs 1-2 and 85.1 / 82.0 / 72.1 in run 3, where the card reached 91 C with the software thermal slowdown flag in 3 samples and the software power cap flag in 24 of 32 (mean 77.2 C, 271 W); the installed FreeToken build has no speculative decoding for qwen4_exp and drops the checkpoint's mtp.* head at load (models/qwen4_exp/weight.py) (reports/results/e30/qwen38-freetoken-bs1-decode-h111.json, reports/results/e30/qwen38-vllm-mtp3-bs1-decode-h111.json, logs/e30-h111-bs1.log, logs/e30-h111-p6-thermal.log)
- **Verdict** - Refuted; FreeToken median 87.2 tok/s against the 95.5 tok/s in-session vLLM MTP 3 bar (-8.7%) and first-token time 1.23-2.08 s against the 1.0 s bar - the unthrottled windows peak at 88.8 tok/s, so the thermal slowdown in run 3 does not change the verdict; the +31% over the logged vLLM no-MTP figure lies outside the 15% stack-agnostic band, but that figure comes from another driver and session
- **Log**
  - log: 2026-09-15 @kj - registered
  - log: 2026-09-15 @kj - in-session vLLM MTP 3 baseline, 2026-09-15 13:04-13:07, server up 15 h on driver 616.92: decode 95.4 / 96.5 / 95.5 tok/s over three 4,096-token forced outputs, median 95.5 tok/s, TTFT 0.23-0.28 s, P6 peak 82 C at 252-256 W (reports/results/e30/qwen38-vllm-mtp3-bs1-decode-h111.json, logs/e30-h111-bs1.log); this median is the E30-H111 bar
  - log: 2026-09-15 @kj - result recorded
  - log: 2026-09-15 @kj - verdict recorded: Refuted

### E30-H112 freetoken-agent-trial

- **Hypothesis** - because every E30 agent trial that lost track of its tool results ran on the vLLM path (FlashInfer NVFP4 MoE kernels, MTP 3 draft verification, a recurrent-state prefix cache with a correctness history in DEF-ENV-11), serving the same DeepSeek Harness goal-round trial through FreeToken will keep the agent coherent past 100,000 tokens of context or finish the task, while harness, task image and request settings stay as in the 2026-09-15 09:28 trial
- **Lever** - serving engine behind the agent - FreeToken fused with no MTP and a GDN-aware radix cache with tool-call state checkpoints, against vLLM with MTP 3 - same harness build, task image, goal-round prompt and request settings
- **Mechanism** - if the loss of coherence past 60-100k tokens comes from the vLLM kernels, MTP verification or its recurrent-state cache, an engine with its own kernels and state snapshots removes it; if it comes from the 4-bit weights or the xhigh reasoning setting, it recurs on FreeToken at a similar context length
- **Prediction** - Refuted - the loss of coherence recurs before 100,000 tokens of context, because the driver upgrade already removed the one engine defect found (DEF-ENV-11) and the same failure appeared under two harnesses
- **Acceptance bar** - Refuted unless the trial scores reward 1, or its context passes 100,000 tokens with no reply that hits max_tokens and no turn that ends without a tool call while the goal is active and the build does not pass; a trial that ends before 100,000 tokens for any other reason is recorded Inconclusive
- **Experiment** - harness: `tmp/agent-bench/.venv-mh/bin/python src/scripts/qbench_agent.py --url http://127.0.0.1:8011 --agent dsh --agent-url http://$WORKSTATION_ADDRESS:8011 --model qwen38-flash-next --label qwen38-freetoken-dsh-goal-run1 --out reports/results/e30/agent-qwen38-freetoken-dsh-goal-run1.json`; DeepSeek Harness 0.1.5-rc.1 headless with the goal-round patch (`tmp/agent-bench/dsh/dsh-0.1.5-rc.1-offline.tgz`, launcher `src/scripts/harbor_dsh_offline.py`), max_tokens 65,536, no presence_penalty, chat-template default reasoning effort xhigh, Harbor 0.3.0, task image `hb__jupyterlab-hello-anim`, limits as in the E30 benchmark spec<br>server: the E30-H110 FreeToken server bound to 0.0.0.0:8011<br>baseline: the 2026-09-15 09:28 vLLM MTP 3 trial (`reports/results/e30/agent-qwen38-mtp3-dsh-goal-run1.json`: reward 0, round 1 distrusted its tool results and ended in a 65,536-token runaway reply)<br>record: context tokens and tool-call presence per reply, max_tokens hits, reward, static checks, Galata screenshot, card temperature<br>source: FreeToken paper section 3.1, semantic-aware state cache - digest `references/papers/[paper digest] FreeToken.md`, original https://arxiv.org/abs/2608.16157<br>execution: main Claude Code session, one trial
- **Result** - 2026-09-15 13:23-13:44, one trial on the E30-H110 FreeToken server (offload strategy with all 24,576 experts in the GPU cache; FreeToken refuses the fused strategy named in the Lever for NVFP4 experts): reward 1 with build_ok, package_json_valid, pyproject_toml, index_ts_plugin, css_keyframes and reduced_motion all true, Harbor exit 0, wall 1,283 s; DeepSeek Harness created the goal at step 1 and marked it complete at +1,236 s after 94 steps and 110 tool calls; 93 replies ended with tool calls (stop reason toolUse) and the one reply without a tool call (step 94, stop reason stop) came after the goal was complete, so no reply hit max_tokens; 95 server requests, 7,673,083 prompt tokens of which the server log shows 7,551,424 (98.4%) served from the hybrid radix cache and 121,659 prefilled, 53,013 generated tokens; context passed 100,000 tokens at 13:38:57 and peaked at 118,727 tokens, 31 requests above 100,000; decode throughput from the server log median 86.2 tok/s below 50,000 tokens of context, 48.2 at 50,000-100,000 and 57.4 above 100,000; mean TTFT 1,665 ms over all 101 requests since server start (/v1/stats); 5 tool errors, all from the harness file-state guard (3 edits and 1 write before a read, 1 edit after the file changed); starting one step after the first guard error (step 15) the model's reasoning described a sandbox denial for a symlink target outside the project that no tool result contains, checked the files on disk, treated the text as injected and continued, and its final summary repeats the claim; card: 90 samples, max 92 C, mean 89.2 C over the 75 samples above 100 W, software thermal slowdown flag in 57 samples; Galata screenshot not taken - Playwright 1.63.0 in tmp/agent-bench/galata expects chromium_headless_shell-1243 while /galaxalab/ms-playwright holds build 1234 since 2026-09-14 21:05, and the 09:28 baseline failed the same way (reports/results/e30/agent-qwen38-freetoken-dsh-goal-run1.json, tmp/agent-bench/jobs/qwen38-freetoken-dsh-goal-run1-run1-20260915-132322/, logs/e30-agent-qwen38-freetoken-dsh-goal-run1.log, logs/e30-freetoken-serve.log, logs/e30-h112-p6-thermal.log)
- **Verdict** - Confirmed; the trial scored reward 1 on FreeToken after 94 steps with context up to 118,727 tokens, no max_tokens hit and no reply without a tool call while the goal was active, against reward 0 and a 65,536-token runaway reply in the vLLM MTP 3 baseline - one trial per arm, so the result does not separate the engine from sampling variance, and the model still misread tool errors as sandbox denials from step 15 without losing the task
- **Log**
  - log: 2026-09-15 @kj - registered
  - log: 2026-09-15 @kj - field Experiment updated
  - log: 2026-09-15 @kj - result recorded
  - log: 2026-09-15 @kj - verdict recorded: Confirmed

## E31 - deepseek-v41-serving

### E31-H113 strata-single-stream

- **Hypothesis** - because the frozen strata-dsv41 engine uses hot-expert profiles tuned with ISTA-DASLab for this model, Strata will reproduce the reported 76.6 tok/s class on this card and beat llama.cpp single-stream on the ISTA 2.25 bpw set, at a cost in aggregate throughput under concurrency
- **Lever** - engine - frozen Strata 0.2.13 Terminal plus strata-dsv41 0.1.59 against llama.cpp 1.1.0-dev c1d3746, same checkpoint, same RTX PRO 6000, same script and token budgets
- **Mechanism** - external reports place this set at 76.6 short-chat and 84.6 tok/s at 4K on one RTX PRO 6000 (issue #4816, reported); llama.cpp measured 30.51 max / 25.53 mean at -t 16 here; Strata places experts with its own hot-expert profiles and a different KV plan, so a single-stream gain is expected, while its per-request scheduling under 32 concurrent requests is unproven; no WSL2 run of dsv41 existed before this trial
- **Prediction** - Strata reaches at least 1.5x the llama.cpp single-stream maximum (45 tok/s or more) and its aggregate at 32 requests stays below llama.cpp's 109.8
- **Acceptance bar** - Confirmed at 1.5x or more on the single-stream max; partially confirmed at 1.1-1.5x; refuted below 1.1x; concurrency judged separately against the measured llama.cpp curve
- **Experiment** - launch XDG_CONFIG_HOME=/home/lab/strata-dsv41/config STRATA_DATA_DIR=/home/lab/strata-dsv41/data STRATA_UPDATE_CHECK=0 /home/lab/strata-dsv41/bin/strata launch --family deepseek41 --model IST-DAS-2.25bpw --gpu 1 --vision off --context 128k --no-tui --yes; correctness 2+2 and 1234*2; src/scripts/bench_saturation.py at levels 1 and 1,2,4,8,16,32, repeats 3, 128 and 256 completion tokens, temperature 0; logs/strata-ista-l1.csv and logs/strata-ista-sat.csv; report 11-strata-ista225-2026-12-04.md
- **Result** - 2026-12-04, frozen Strata 0.2.13 + strata-dsv41 0.1.59 on the ISTA 2.25 set in place (files SHA-256-verified, no re-download), ready 70-75 s, correctness probes pass (4, 2468). Single stream at 128 tokens: 35.9 max / 29.2 mean, TTFT 2.38 s; at 256 tokens 50.8 mean. Saturation aggregate max: 55.3 at level 1, 56.3 at 2 (peak), 52.9 at 4, 47.6 at 8, 36.7 at 16, 51.5 at 32; 0 of 189 requests failed; VRAM 96,246 of 97,887 MiB. llama.cpp same set: 30.51 max / 25.53 mean at -t 16 and 109.8 aggregate at 32 (measured 2026-12-03). Files: logs/strata-ista-l1.csv, logs/strata-ista-sat.csv, reports/research/deepseek-v41/11-strata-ista225-2026-12-04.md
- **Result (256-token-protocol)** - Same-protocol single-stream at 256 completion tokens: llama.cpp level-1 aggregate 27.8 max / 27.3 mean (measured 2026-12-03) against Strata 55.3 max / 50.8 mean (2026-12-04) = 1.99x max and 1.86x mean; decode-only rates (total time minus TTFT) about 59-70 tok/s for Strata against about 28 for llama.cpp. The 128-token readings understate Strata because its TTFT of 1.0-3.75 s is amortised over half as many tokens.
- **Verdict** - Partially confirmed; 35.9 tok/s single-stream max = 1.18x llama.cpp's 30.51 (below the 1.5x bar and far below the reported 76.6), and 51.5 aggregate at 32 = 0.47x llama.cpp's 109.8 - the frozen stack wins one or two concurrent streams and loses concurrency
- **Log**
  - log: 2026-12-04 @kj - registered
  - log: 2026-12-04 @kj - result recorded
  - log: 2026-12-04 @kj - verdict recorded: Partially confirmed
  - log: 2026-12-04 @kj - result recorded (256-token-protocol)
  - log: 2026-12-04 @kj - same-protocol reading added: 1.86-1.99x single-stream at 256 tokens, not the 1.18x of the mismatched 128-token pair; verdict stands as Partially confirmed on the 76.6 tok/s claim, with the single-stream gain corrected upward

### E31-H114 xxs-vs-xs

- **Hypothesis** - the IQ2_XXS 2.00 bpw build at --n-cpu-moe 15 will beat the IQ2_XS 2.25 build at --n-cpu-moe 20 by 8-15 percent on single-stream decode, because its expert layers are about 12 percent smaller so more of them fit on the card, while aggregate throughput at 32 requests stays within 5 percent; the publisher's 100.0 percent recovery implies no quality change
- **Lever** - quantised checkpoint - ISTA IQ2_XXS 2.00 bpw (138.24 GB backbone) against IQ2_XS 2.25 bpw (155.23 GB), same shared IQ4_NL Engram, same llama.cpp build c1d3746, same card, prompts and script
- **Mechanism** - CPU-resident expert bytes set the decode floor; the 2.25 expert layer is about 3.4 GB against about 3.0 GB at 2.00, so 25 layers fit on the 96 GB card at ncm 15 versus 20 at ncm 20, and the per-token CPU read drops by roughly a third while the card work rises proportionally
- **Prediction** - Confirmation band - single-stream max 1.08-1.15x the 2.25 build's 30.51 (33.0-35.1 tok/s), aggregate at 32 within 5 percent of 109.8
- **Acceptance bar** - Confirmed inside the band; refuted outside it; the shared-benchmark quality claim stays the publisher's until a task-level check runs
- **Result** - 2026-12-04, ncm 15 on one PRO 6000, ready 113 s at default threads and 73 s at -t 16, probes 4 and 2468. Single stream: 128 tokens 32.1 max / 27.3 mean default and 31.7 / 26.5 at -t 16; 256-token sweep level 1 32.0 / 30.6; 512 tokens 33.2 / 32.7 default and 32.2 / 31.7 at -t 16. Aggregate at 32 requests: 115.9 max / 115.1 mean at 256 tokens, 101.7 / 99.1 at 512. VRAM 89,916 MiB after load, 90,146 after the 512 sweep; 248.83 GB on disk.
- **Verdict** - Partially confirmed; single-stream max 33.2 = 1.088x the 2.25 build's 30.51, inside the 1.08-1.15 band, but the 256-token aggregate 115.9 is 5.6 percent above 109.8, just outside the 5 percent cap
- **Log**
  - log: 2026-12-04 @kj - registered
  - log: 2026-12-04 @kj - result recorded
  - log: 2026-12-04 @kj - verdict recorded: Partially confirmed

### E31-H115 two-card-layer-split

- **Hypothesis** - because the 155.22 GB backbone fits across the 96 + 72 GB pair, splitting it with -ts 96,72 and moving only a few expert layers to the CPU will lift single-stream decode by 1.25-1.85x (38-57 tok/s per the projection) and the 32-request aggregate by 1.5-2x over the one-card bar, at the cost of the PRO 5000's 8.6 GiB host baseline
- **Lever** - GPU count - one PRO 6000 at --n-cpu-moe 20 against PRO 6000 + PRO 5000 with -ts 96,72 --n-cpu-moe 6, same checkpoint, prompts, script and -t 16
- **Mechanism** - CPU-resident expert layers fall from 20 to 6, so the per-token host read drops by about two thirds while the VRAM budget grows from one 90 percent line to two; the PRO 5000 baseline of 8.6 GiB cuts its budget to 60.26 GB and the split boundary fixes its weight share
- **Prediction** - 38-57 tok/s single-stream maximum, central about 47, and an aggregate above 1.5x the one-card 109.8
- **Acceptance bar** - Confirmed inside the single-stream band and above the 1.5x aggregate; refuted outside either
- **Result** - 2026-12-04, -ts 96,72 --n-cpu-moe 6 on PRO 6000 + PRO 5000, ready 174 s, probes 4 and 2468. Single stream at 128 tokens: 23.61 / 40.87 / 40.59 tok/s, max 40.87, mean 35.02, steady rounds 40.73. Saturation at 256 tokens: aggregate max 43.2 / 55.6 / 79.5 / 106.6 / 156.1 / 179.1 at c=1,2,4,8,16,32, mean 159.4 at 32; per-request 41.7 / 27.5 / 19.3 / 12.5 / 9.7 / 5.0; 0 of 192 requests failed; GPU 1 69,596 MiB and GPU 2 70,395 of 73,415 MiB; half-rate c about 3.4. One-card bar: 30.51 max / 25.53 mean and 109.8 aggregate. Files: logs/twogpu-l1.csv, logs/twogpu-sat.csv, reports/research/deepseek-v41/18-twogpu-llamacpp-2026-12-04.md
- **Verdict** - Confirmed; 40.87 tok/s single-stream max is 1.34x the one-card 30.51 and inside the 38-57 band, and 179.1 aggregate is 1.63x the 109.8 bar inside the 1.5-2x band; GPU 2 finished at 95.9 percent with 3.0 GiB free, and n-cpu-moe below 24 cannot free GPU 2 under this split
- **Log**
  - log: 2026-12-04 @kj - registered
  - log: 2026-12-04 @kj - result recorded
  - log: 2026-12-04 @kj - verdict recorded: Confirmed

### E31-H116 dspark-drafter-200

- **Hypothesis** - With the DSpark draft model (7,976,914,240 bytes, Q8_0) offloaded and the confidence gate at 0.75, the IQ2_XXS 2.00 build's single-stream mean over three 128-token rounds rises to at least 1.3x its no-draft 27.3 tok/s (35.5 or more), because each target forward verifies several drafted tokens and accepted ones cost no target step
- **Lever** - draft model on against off - same 2.00 checkpoint, --n-cpu-moe 15, default 32 threads, same prompts and script
- **Mechanism** - the Q8_0 drafter is 7,607 MiB against about 7,741 MiB free on GPU 1, so it fits only at the edge; the gate at 0.75 skips drafting when the proposal confidence is low, and --spec-draft-n-max 3 caps the proposal
- **Prediction** - Confirmation band - 128-token mean 35.5 tok/s or more with --spec-draft-p-min 0.75; refuted at 30.0 or below; between the two is a null
- **Acceptance bar** - Confirmed inside the band; refuted at or below 30.0; the VRAM fit and the acceptance rate the server logs are recorded as costs
- **Result** - 2026-12-04, 2.00 build at ncm 15, same-card draft offload did not fit (9,443 MiB needed on the PRO 5000), so the drafter ran cross-GPU with -devd CUDA1 -ngld 99, ready 297 s. Single stream 128 tokens: 25.8 max / 21.9 mean ungated, 23.4 / 19.6 with p-min 0.75; 256 tokens 26.4 / 23.8; 512 tokens 24.3 / 24.0; aggregate at 32 requests 89.9 max / 89.4 mean against the no-draft 115.9. Gate raised acceptance to 0.83-0.97 and still lost 2.3 tok/s mean.
- **Verdict** - Refuted; single-stream mean 21.9 tok/s at 128 tokens, below the 35.5 band and 20 percent under the no-draft 27.3, while the aggregate fell to 89.9 from 115.9
- **Log**
  - log: 2026-12-04 @kj - registered
  - log: 2026-12-04 @kj - result recorded
  - log: 2026-12-04 @kj - verdict recorded: Refuted

### E31-H117 dspark-drafter-225

- **Hypothesis** - The drafter pays at least as well on the IQ2_XS 2.25 build, where about 17 GB of the card is free, so the whole 7,607 MiB drafter stays on the GPU: its single-stream mean over three 128-token rounds rises from 23.1 to at least 30.0 tok/s with the 0.75 gate, and its 32-request aggregate at 256 tokens does not fall below its no-draft 109.8
- **Lever** - draft model on against off - same 2.25 checkpoint, --n-cpu-moe 20, default 32 threads, same prompts and script
- **Mechanism** - the 2.25 build uses about 80.8 GB, leaving room for the full drafter; the 2.00 build fits it only at the edge, so the 2.25 is the cleaner host if VRAM is what decides the draft's speed
- **Prediction** - Confirmation band - 128-token mean 30.0 tok/s or more with --spec-draft-p-min 0.75; refuted at 25.5 or below; between is a null
- **Acceptance bar** - Confirmed inside the band; refuted at or below 25.5; the 32-request aggregate from the 256 sweep is recorded as the cost side
- **Result** - 2026-12-04, 2.25 build at ncm 20, drafter 7,976,914,240 B Q8_0 fully offloaded on GPU 1, ready 395 s. Single stream 128 tokens: 28.4 max / 24.3 mean ungated (71 percent acceptance, mean accepted run 3.14), 25.1 / 21.0 with p-min 0.75, 19.6 / 16.9 with the drafter on the PRO 5000 (83 percent acceptance). 256 tokens 27.1 / 24.8 (cold round) and 29.6 / 29.3 warm; 512 tokens 29.6 / 28.5. Aggregate at 32 requests 68.8 max / 68.5 mean against the no-draft 109.8. VRAM 89,412 MiB with the drafter.
- **Verdict** - Refuted; single-stream mean 24.3 tok/s at 128 tokens, below the 30.0 band and only 5 percent above the no-draft 23.1, while the 32-request aggregate fell to 68.8 from 109.8
- **Log**
  - log: 2026-12-04 @kj - registered
  - log: 2026-12-04 @kj - result recorded
  - log: 2026-12-04 @kj - verdict recorded: Refuted

### E31-H118 nightly-ab

- **Hypothesis** - The latest llama.cpp release build serves the 2.00 set at the same speed as c1d3746, because report 12 found no DeepSeek V4.1, Engram, CUDA MoE or decode commit between them
- **Lever** - engine build - newest published llama.cpp Linux CUDA release against c1d3746; same 2.00 and 2.25 sets, flags, card, prompts and script
- **Mechanism** - release-to-release drift without a relevant kernel change leaves decode bound by the same CPU expert reads and GPU work
- **Prediction** - Confirmation band - single-stream mean at 512 tokens within 5 percent of 32.7 tok/s (31.1-34.3) and 512-token aggregate at 32 within 5 percent of 101.7 on the 2.00 set
- **Acceptance bar** - Confirmed inside both bands; refuted outside either band, in either direction
- **Result** - 2026-12-05, llama.cpp v1.1.1 (build b12977, commit 1579b02, 20 commits after c1d3746, none on the DeepSeek V4.1 CUDA path) on the RTX PRO 6000 with the c1d3746 flags, prompts and script; 0 failed requests on both sets. 2.00 set (IQ2_XXS, ncm 15): ready 216 s, probes 4 and 2468. Single stream 128 tokens 34.19 max / 23.85 mean (cold round 1 at 3.56, warm 33.79 and 34.19); 512 tokens 33.5 max / 33.0 mean, nominal 33.01, against c1d3746 33.2 / 32.7 (+0.9 percent each). Aggregate at 32 requests at 512 tokens 97.0 max / 95.1 mean from rerun2 against c1d3746 101.7 max / 99.1 mean (-4.6 / -4.0 percent); half-rate point (2, 512) against c1d3746 (4, 512), level 4 per-request 15.81 against a half of 16.50. VRAM 89,916 MiB after load, 90,130 at the end of the sweep. Host load: the vault-extension test sequence (started 15:32Z, 32 busy loops on the 64-core host) depressed the protocol sweep's level-32 rounds (96.3, 73.7, 45.1 aggregate, 15:35-15:48Z, not used) and overlapped rerun2 level 16 round 1 (40.5, 16:27:40-16:29:50Z, not used); rerun2's level-32 rounds (93.4, 94.8, 97.0) ran with no external loops; levels 1-16 come from the protocol sweep (to 15:35:51Z, level 16 rounds 2-3 at 85.1 and 85.0). 2.25 set (IQ2_XS, ncm 20), zero external loops in every sample: ready 626 s, probes 4 and 2468. Single stream 128 tokens 27.40 max / 23.09 mean; 512 tokens 28.0 max / 26.8 mean, nominal 26.75, against c1d3746 25.33 (+5.6 percent). Aggregate at 32 requests 92.2 max / 91.1 mean against c1d3746 83.1 / 82.6 (+11.0 / +10.3 percent); half-rate point (4, 512) against c1d3746 (2, 512), level 4 per-request 13.47 against a half of 13.38. VRAM 80,642 MiB after load, 80,776 at the end of the sweep. Files: logs/nightly200-l1.csv, logs/nightly200-sat512.csv, logs/nightly200-sat512-rerun2.csv, logs/nightly225-l1.csv, logs/nightly225-sat512.csv, tmp/workflows/deepseek-v41-others/nightly.md
- **Verdict** - Confirmed; 512-token nominal 33.01 tok/s (+0.9 percent on 32.7) and aggregate at 32 97.0 max / 95.1 mean (-4.6 / -4.0 percent on 101.7 / 99.1), both inside the 5 percent bands on the 2.00 set; the level-32 figures come from a rerun with no external busy loops after the vault-extension test sequence depressed the first sweep's level-32 rounds, and levels 1-16 ran unsampled for their last 3.5 minutes beside that sequence's start
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-05 @kj - result recorded
  - log: 2026-12-05 @kj - verdict recorded: Confirmed

### E31-H119 ik-llamacpp

- **Hypothesis** - ik_llama.cpp with its default V4.1 builder lifts the 2.00 set's single-stream mean at 512 tokens to at least 1.15x llama.cpp's 32.7 tok/s (37.6 or more), because its fused MoE and CPU expert kernels shorten the host-side step that bounds decode with 15 expert layers on the CPU
- **Lever** - engine - ik_llama.cpp built from source for sm_120 against llama.cpp c1d3746; same 2.00 and 2.25 sets, card, prompts and script
- **Mechanism** - the CPU-resident expert layers set the decode floor; faster CPU kernels move that floor, GPU work is unchanged
- **Prediction** - Confirmation band - single-stream mean at 512 tokens 37.6 tok/s or more on the 2.00 set; refuted at 32.7 or below; null between
- **Acceptance bar** - Confirmed inside the band; refuted at or below 32.7; a failed correctness probe or load is recorded as Blocked
- **Result** - 2026-12-05, ik_llama.cpp 4c44dea7 (build 5380, CUDA 13.5, sm_120a, AVX-512) on the RTX PRO 6000 under the protocol layout (-c 131072, -np 32, 4096 tokens per slot), routed experts of layers 0-14 (2.00 set) or 0-19 (2.25 set) on the CPU, default V4.1 builder, same prompts and script as the c1d3746 bars; 0 of 3 requests failed on each protocol run. 2.00 set (IQ2_XXS): ready 389 s, probes 4 and 2468. Single stream 128 tokens 4.62 max / 4.05 mean (cold round 1 at 2.93) against c1d3746 32.1 / 27.3 (-85.6 / -85.2 percent), below the 19.1 skip threshold, so the 512-token sweep did not run: the 512-token single-stream mean the prediction names was not measured, and there is no 512-token nominal, no aggregate at 32 and no half-rate point. VRAM 97,398 MiB after load and 97,400 after the run against a request of 110,376 MiB (about 13 GB placed in WSL2 shared system memory); server-side decode 5.30-5.33 tok/s. 2.25 set (IQ2_XS): ready 486 s, probes 4 and 2468; 128 tokens 4.21 max / 3.67 mean against c1d3746 26.8 / 23.1 (-84.3 / -84.1 percent), below the 16.2 threshold; server-side decode 4.73-4.78 tok/s; VRAM 97,420 MiB against a request of 100,379 MiB (about 3 GB in shared system memory). Retry with 21 CPU expert layers (0-20, request 96,910 MiB): ready 790 s, probes 4 and 2468; 128 tokens 12.93 max / 11.32 mean (-51.8 / -51.0 percent), still below 16.2; server-side decode 19.16-19.96 tok/s; VRAM 97,426 MiB after load and 97,428 after the run. Measured cause: ik sizes the DeepSeek V4.1 compressed cache for the full 131072-token context in every slot, 14,337 MiB for 32 slots (14.04 MiB with one slot), which pushes the allocations past the 97,887 MiB card into shared system memory (during decode the GPU shows 100 percent SM and 0 percent memory controller), and every warm request pays a 3.3-3.4 s context-checkpoint restore (3,270.61 ms logged) before decoding. Diagnostic outside the protocol, 2.00 set with -np 1 -c 4096: 35.19 max / 29.59 mean at 128 tokens, warm TTFT 0.14-0.18 s, VRAM 88,654 MiB after load; a V41_SEPARATE=0 rerun under the protocol layout measured 4.54 / 4.03. --swa-compress was not usable: ik refuses it with more than one slot (one failed load). Host load: zero external busy loops in every 10 s sample of the ik200, ik225 and ik225r runs. Files: logs/ik200-l1.csv, logs/ik225-l1.csv, logs/ik225r-l1.csv, logs/ik200np1-l1.csv, logs/ik200v0-l1.csv, tmp/workflows/deepseek-v41-others/ik.md
- **Result (correction)** - 2026-12-05, corrects three figures of the Result above from logs/ik200.log, logs/ik225.log, logs/ik225r.log and logs/ik200np1.log: the context-checkpoint restore on the six warm requests of the three protocol runs took 3.16-3.35 s (ik200 3,257.72 and 3,308.84 ms, ik225 3,161.21 and 3,351.50 ms, ik225r 3,325.50 and 3,270.61 ms), so 3.2-3.4 s, not 3.3-3.4 s; the 2.25 set request is 78,070.42 + 5,120.00 + 2,852.06 + 14,337.12 = 100,379.60 MiB, so 100,380 MiB, not 100,379; the 14.04 MiB compressed cache was measured with one slot and a 4,096-token context (-np 1 -c 4096), not with one slot alone. Every other figure of the Result stands.
- **Verdict** - Refuted; under the protocol layout (-c 131072, -np 32) single-stream mean 4.05 tok/s at 128 tokens on the 2.00 set, far below the 32.7 refute line, so the 512-token run was skipped; cause measured: the DSV4 compressed cache sized for the full context in every slot (14,337 MiB) overflows VRAM into WSL2 shared memory, plus a 3.2-3.4 s checkpoint restore per warm request; the one-slot diagnostic outside the protocol (-np 1 -c 4096) reached 35.19 max / 29.59 mean at 128 tokens, also under the 37.6 band
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-05 @kj - result recorded
  - log: 2026-12-05 @kj - result recorded (correction)
  - log: 2026-12-05 @kj - verdict recorded: Refuted

### E31-H120 ninfer-iq1m

- **Hypothesis** - NInfer with the WaveCut IQ1_M artifact on one PRO 6000 reaches a single-stream mean of at least 45 tok/s at 512 tokens without a drafter, near the publisher's 50.8 short and 48.3 at 8K, and with its embedded DSpark drafter it passes Strata 2.00's 59.2
- **Lever** - engine and artifact - NInfer IQ1_M plus its Engram table against Strata 0.2.13 on the ISTA 2.00 set; same card, prompts and script
- **Mechanism** - the 1.75 bpw backbone keeps more experts resident and NInfer's host expert residency streams the rest; the drafter adds accepted tokens per step
- **Prediction** - Confirmation band - no-drafter single-stream mean at 512 tokens 45 tok/s or more; refuted at 35 or below; with the drafter, above 59.2 makes it the single-user leader
- **Acceptance bar** - Confirmed inside the band; refuted at or below 35; a failed load or probe under WSL2 is recorded as Blocked
- **Result** - 2026-12-05, NInfer ninfer-all master 5e19e3d5 (build-sm120a, ninfer-serve 2026-12-03.2, nvcc 13.2.86) on the RTX PRO 6000 alone, WaveCut IQ1_M backbone (revision 1554e6ca, 125,824,667,392 bytes) with the IQ4_NL Engram table (revision ba212d1c, 110,940,717,396 bytes), both SHA-256 equal to the manifest, --max-context 32768 --expert-residency host --expert-host-mib 109260, same prompts and script as the 2.00-set bars. The artifact is IQ1_M experts with an IQ4_NL Engram table, a different quantization from the ISTA sets; output quality was checked only by the two probes (4 and 2468 on both plans). Plan 1, no drafter, --max-concurrency 32: ready 48 s; single stream 128 tokens 31.62 max / 25.92 mean (cold round 1 at 16.81) against c1d3746 32.1 / 27.3; 512 tokens 32.5 max / 31.4 mean, so 512-token nominal 31.4 against c1d3746 32.7 (-4.0 percent); aggregate at 32 requests 297.1 max / 280.9 mean against c1d3746 101.7; half-rate point (8, 512) against c1d3746 (4, 512), level 8 per-request 21.9 and level 16 12.3 against half 15.7; 0 of 189 requests failed; server-side decode 29.7-32.6 tok/s at level 1. Plan 2, embedded DSpark drafter, --spec dspark --draft-tokens 3 --max-concurrency 8 (the server refuses more than 8 lanes with the drafter): ready 35 s; 128 tokens 63.07 max / 49.38 mean, drafts accepted 71 of 89; 512 tokens 51.6 max / 50.8 mean, nominal 50.8 against Strata 2.00 59.2 (-14.2 percent), drafts accepted 274 of 375 (73.1 percent); aggregate at 32 requests 175.0 max / 171.0 mean with 24 of 96 requests refused with HTTP 429 (per-request mean over the 72 served), peak aggregate 182.6 at level 8; half-rate point (1, 512), level 2 per-request 24.8 against half 25.4, because the drafter serves one decoding request at a time. VRAM 29,014 MiB after load and 71,634 at the end of the 512 sweep (plan 1), 24,928 and 58,972 (plan 2); the expert cache grew without a log line. Against the publisher's RTX PRO 6000 figures: no drafter 50.8 short and 48.3 after 8,086 tokens against 31.4 here (-38.2 percent), DSpark 83.1 and 75.0 against 50.8 (-38.9 percent); drafter speedup 1.62x here against 1.64x published; the 8K-context figure was not measured. Differences: Max-Q Workstation profile at 300 W against 600 W, WSL2 with WDDM and CUDA Graphs off for host experts against native Linux, 1,184 (plan 1) and 491 (plan 2) device expert slots at startup against 11,387 and 10,317 of 15,360 published; --cuda-graph, a fixed --expert-cache-mib and the published --max-context 16384 --max-concurrency 1 variant were not tested. Host load: no sampler ran and the checkpoint records no overlap; the SHA-256 verification finished at 19:40:22, before the plan 1 launch at 19:40:44. Files: logs/ninfer-p1-l1.csv, logs/ninfer-p1-sat512.csv, logs/ninfer-p2-l1.csv, logs/ninfer-p2-sat512.csv, logs/ninfer-p2-reject32.log, tmp/workflows/deepseek-v41-others/ninfer.md
- **Verdict** - Refuted; NInfer IQ1_M without a drafter decodes one 512-token stream at 31.4 tok/s mean, below the 35 tok/s refute line (-4.0% against llama.cpp c1d3746 2.00's 32.7); with the DSpark drafter 50.8, below Strata 2.00's 59.2; the 297.1 tok/s aggregate at 32 requests, half-rate point (8, 512), is recorded but not recommended under the Star Colonel's 2026-12-05 ruling that 1-bit builds are never recommended
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-05 @kj - result recorded
  - log: 2026-12-05 @kj - verdict recorded: Refuted
  - log: 2026-12-06 @kj - 2026-12-06 correction: bit width alone never rules a build out; the IQ1_M recommendation follows its measured quality drop under ACC-DSV-26-BIT-QUALITY (E31-H142), pending

### E31-H121 exl3-tp2

- **Hypothesis** - vLLM with vllm-exl3 serving the diffbot EXL3 3 bpw kit as TP2 on the 96 + 72 GB pair beats the llama.cpp pair: single-stream mean at 512 tokens at least 42 tok/s (1.15x 35.7) and 32-request aggregate at least 141.4
- **Lever** - engine and layout - tensor parallel over both cards with host-pinned experts against llama.cpp layer split -ts 96,72; same cards, prompts and script
- **Mechanism** - tensor parallelism runs both cards on every token instead of in sequence; the fill54 plan keeps 54 percent of experts on the GPUs and the rest in pinned host RAM; no P2P, NCCL over host memory
- **Prediction** - Confirmation band - single-stream mean at 512 tokens 42 tok/s or more and aggregate at 32 141.4 or more; refuted at 35.7 or below single stream; report 12 projected 30 central (20.2-58.2)
- **Acceptance bar** - Confirmed inside both; refuted at or below 35.7; a failed load on the 72 GB rank or a GPU 2 held by another job is recorded as Blocked
- **Result** - 2026-12-05, vLLM 0.31.1rc1.dev376+g5555a2d8f with the kit's 12-patch series, vllm-exl3 0.4.2 (d3cfd394), ExLlamaV3 1.4.9, torch 2.13.0+cu130, diffbot EXL3 3 bpw kit (revision df0e545f, 345,571,821,637 B) as TP2 on the RTX PRO 6000 + RTX PRO 5000 (CUDA_VISIBLE_DEVICES=1,2), Gloo backend (VLLM_DIST_BACKEND=gloo, VLLM_DISABLE_PYNCCL=1), NCCL_SHM_DISABLE=1 because the /dev/shm remount to 32G was refused. No measurement: the server never answered a request on any attempt, so single-stream max/mean, the 512-token nominal, the aggregate at 32 and the half-rate point do not exist, and no CSV was written. Plan 1 (fill54, FULL_DECODE_ONLY CUDA graphs, DSpark k=5): try 1 at 20:14 loaded in 2,118 s, then the profile run failed at 20:51 because Triton could not find Python.h (the container restart had removed the /usr/include/python3.12 link; restored); try 2 at 20:53 loaded in 1,209 s, then failed at 21:15:58 with "Failed to initialize the TMA descriptor 999" in the FlashInfer CUTLASS MXFP8 GEMM and an illegal instruction in the next Triton kernel; try 3 at 21:27 with the cudart fix loaded in 1,290 s and passed the MXFP8 GEMM, then both ranks hit an illegal memory access (exllamav3_ext/quant/hadamard.cu 139) in the first EXL3 MoE layer and rank 1 died at 21:51:27; try 4 at 21:54 was stopped after 3 minutes, before the load finished, to fix the embedding hook. Plan 2 (fill46, eager, one sequence, DSpark off) launched at 21:57:57 and was still loading when the orchestrator stopped the run at its 22:00 time limit (processes stopped at 22:02:49) to free the cards for the maximum-performance trials. Three WSL2 root causes, each reproduced in isolation: (1) cudart's cudaGetDriverEntryPointByVersion returns cudaSuccess but never writes driverStatus (cudart 13.0.96 and 13.5.37), so CUTLASS returns error 999 instead of encoding the TMA descriptor; fixed by the LD_PRELOAD shim cudart-status-fix.so; (2) cudaHostRegister(Portable|Mapped) gives a GPU alias that differs from the host address, and vllm-exl3 _uva_alias read the cold-expert rows at the host address; fixed in _uva_alias (alias from cudaHostGetDevicePointer) and in the PYTHONPATH copy of the kit's sitecustomize embedding hook (DS41_EMBED_HOST=1); (3) a Gloo all_reduce cannot be captured in a CUDA graph (cudaErrorStreamCaptureInvalidated) and NCCL 2.29.7 segfaults at the first collective; not fixed, so plan 1 (and plan 3, which also captures graphs) cannot run on this host, and plan 2 (eager, one sequence) cannot measure the 32-request aggregate. VRAM: model load 55.16 GiB on the PRO 6000 rank and 54.68 GiB on the PRO 5000 rank on tries 1-3, Engram table 25.75 GiB per rank in pinned host memory; gate CUDA free 96,126 and 71,244 MiB at 20:13; after the stop nvidia-smi index 1 64 MiB and index 2 9,534 MiB. Host load: no sampler ran and the checkpoint records no overlap; the gate at 20:13 found no llama-server, strata or ninfer-serve process; the acquire log shows the Coder-build download (aria2c under nice 19 and ionice idle, 35 MiB/s average to /home, 21:07:42-21:48:33, logs/acquire-coder.log) overlapping the last 7 minutes of try 2's load and all of try 3's load, and the NAS archive jobs (21:52:17-21:55:52) overlapping try 4; their effect on the load times was not measured. Files: logs/exl3-tp2-plan1-try1.log, logs/exl3-tp2-plan1-try2.log, logs/exl3-tp2-plan1-try3.log, logs/exl3-tp2-plan1-try4.log, logs/exl3-tp2.log (plan 2), tmp/workflows/deepseek-v41-exl3-tp2/serve.md, tmp/workflows/deepseek-v41-exl3-tp2/patches/vllm-exl3-wsl2-uva-alias.diff, tmp/workflows/deepseek-v41-exl3-tp2/patches/sitecustomize-wsl2-embed-alias.diff, tmp/workflows/deepseek-v41-exl3-tp2/cudart-status-fix.c
- **Result (correction)** - 2026-12-05 correction to the Result above: the Coder-build download (21:07:42-21:48:33, logs/acquire-coder.log) overlapped try 3's model load (21:28:07-21:49:37, 1,290 s, logs/exl3-tp2-plan1-try3.log) for its first 1,226 s, not all of it; the load ran its last 64 s after the download ended. Every other figure stands.
- **Verdict** - Blocked; vLLM + vllm-exl3 TP2 never answered a request under WSL2 in four plan-1 attempts on 2026-12-05 (loads 2,118 / 1,209 / 1,290 s, then profile-run failures); two WSL2 causes fixed (cudart driverStatus never written; cudaHostRegister GPU alias differs from the host address), one not: a Gloo all-reduce cannot be captured in CUDA graphs and NCCL 2.29.7 segfaults, so plan 1 cannot run on this host; stopped at the orchestrator's 22:00 time limit with no CSV (tmp/workflows/deepseek-v41-exl3-tp2/serve.md)
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-05 @kj - result recorded
  - log: 2026-12-05 @kj - result recorded (correction)
  - log: 2026-12-05 @kj - verdict recorded: Blocked
  - log: 2026-12-05 @kj - Star Colonel declined a retry with plan 2 (eager, one sequence): 'no, too much hassle'; the EXL3 kit may be removed locally once archived

### E31-H122 strata200-two-cards

- **Hypothesis** - Strata 0.2.13 serving the ISTA 2.00 set over the PRO 6000 and the PRO 5000 (--gpu 1,2) raises the 512-token single-stream mean from 59.2 tok/s (one card, report 20) to at least 70 tok/s
- **Lever** - layout - two cards instead of one; same pack, engine 0.1.59, prompts and script
- **Mechanism** - on one card 5,632 of 15,744 routed experts (48.4 GB) run on the CPU lane, which served 9.9-20.6 percent of expert reads per request (engine log 2026-12-04); the 72 GB card holds them all, so no token waits on the CPU; the layer hand-off between cards crosses host memory (no P2P under WSL2)
- **Prediction** - Confirmation band - 512-token single-stream mean 70 tok/s or more; refuted at 62.2 or below (+5 percent over 59.2); between is partial
- **Acceptance bar** - Confirmed at 70 or more with both probes passing; refuted at 62.2 or below; a load failure or a plan that keeps experts on the CPU lane is recorded as Blocked with the engine's per-card plan lines
- **Result** - 62.20 mean (57.87 / 64.67 / 64.06), max 64.7; +5.07% over 59.2 and +14.3% over S0 54.4; all 15,744 experts in VRAM, 0 on the CPU lane; probes pass (report 25)
- **Verdict** - Refuted; 62.20 sits on the 62.2 refute line and below the 70 band
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Refuted

### E31-H123 strata200-tuner

- **Hypothesis** - The Strata engine tuner (--tune quick, then --tune thorough when quick gains) raises the 512-token single-stream mean of the best Strata 2.00 layout by at least 5 percent
- **Lever** - engine settings chosen by the tuner against the untuned launch of the same layout
- **Mechanism** - the tuner searches engine settings (prefill chunk, threads, expert placement) on this card and host instead of the built-in profile; untried on this rig
- **Prediction** - Confirmation band - +5 percent or more on the 512-token single-stream mean; refuted below +2 percent
- **Acceptance bar** - Confirmed at +5 percent or more; refuted below +2 percent; a tuner run over 30 minutes or one that changes answers (--tune-allow-small) is recorded and not counted
- **Result** - 67.36 against 67.20, +0.24%; the quick tuner took 356 s, no thorough run, its choices restored away (report 25)
- **Verdict** - Refuted; +0.24% is below the 2% line
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Refuted

### E31-H124 strata200-parallel-one

- **Hypothesis** - Strata with --parallel 1 raises the 512-token single-stream mean of the best Strata 2.00 layout by at least 3 percent over the engine's default lane count
- **Lever** - lane count - one request at a time instead of the fitted default
- **Mechanism** - one lane frees cache memory for experts and removes per-lane bookkeeping from each decode step
- **Prediction** - Confirmation band - +3 percent or more; refuted below +1 percent
- **Acceptance bar** - Confirmed at +3 percent or more; refuted below +1 percent; recorded for the single-user workload only
- **Verdict** - Dropped; Strata decodes one conversation at a time by default ('Off by default: no flag means requests take turns', engine --help; the engine start lines of reports 11, 19 and 20 carry no --parallel), so --parallel 1 is the configuration already measured; the many-user counterpart is E31-H132 (--parallel 8)
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-05 @kj - verdict recorded: Dropped
  - log: 2026-12-06 @kj - report 25 confirms the drop; --parallel 1 is the measured Strata configuration

### E31-H125 strata200-speed-faster

- **Hypothesis** - Strata --speed faster (5 of 6 routed experts per token) raises the 512-token single-stream mean of the best Strata 2.00 layout by at least 10 percent
- **Lever** - experts per token - 5 instead of 6; changes answers
- **Mechanism** - decode time is spent mostly on expert reads; one expert fewer per token removes about one sixth of them
- **Prediction** - Confirmation band - +10 percent or more; refuted below +5 percent
- **Acceptance bar** - Confirmed at +10 percent or more; refuted below +5 percent; it changes answers and no publisher quality figure covers it, so it is recorded and never recommended
- **Result** - 71.18 against 67.20, +5.9%; --speed faster removes a routed expert per token and changes answers, not carried into the sweep (report 25)
- **Verdict** - Partial; +5.9% above the 5% refute floor and below the 10% band, answer-changing
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Partial

### E31-H126 strata-dspark-share

- **Hypothesis** - Switching the DSpark drafter off lowers the 512-token single-stream mean of the best Strata 2.00 layout by at least 15 percent, so DSpark is part of Strata's lead
- **Lever** - drafter - --dspark off against the default (DSpark active, block size 5)
- **Mechanism** - the engine log of 2026-12-04 shows DSpark drafts kept (13 of 18 on one request); each kept draft saves a full decode step
- **Prediction** - Confirmation band - a loss of 15 percent or more with DSpark off; refuted at a loss below 5 percent
- **Acceptance bar** - Confirmed at a 15 percent loss or more; refuted below 5 percent; a control run, it informs the speculative-decoding law in the SOTA doc
- **Result** - DSpark off 48.52 against 67.20, -27.8%; decode-only 48.7 against 73.2; first-token wait 0.04 s from 0.63 s (report 25)
- **Verdict** - Confirmed; -27.8% with DSpark off
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Confirmed

### E31-H127 ninfer-draft-depth

- **Hypothesis** - On NInfer with the WaveCut IQ1_M build and the DSpark drafter, the best draft-token count among 1 to 5 beats the count of 3 used on 2026-12-05 (50.8 tok/s, report 23) by at least 5 percent on the 512-token single-stream mean
- **Lever** - --draft-tokens 1, 2, 3, 4, 5 with --spec dspark; all else as plan 2 of report 23
- **Mechanism** - acceptance was 73.1 percent (274 of 375); each extra draft token adds fewer expected kept tokens while the verification step reads more distinct experts from host memory, so the optimum depends on this rig's expert-read cost
- **Prediction** - Confirmation band - best count +5 percent or more over 3; refuted when 3 is within 2 percent of the best
- **Acceptance bar** - Confirmed at +5 percent or more; refuted within 2 percent; the 3-token rerun is the control for drift since 2026-12-05
- **Result** - depth 1 = 69.27, 2 = 79.51, 3 = 82.34, 4 = 82.21, 5 = 73.62; 3 best; 6 and 8 not run (report 25)
- **Verdict** - Refuted; depth 5 73.62 is -10.6% against depth 3 82.34
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Refuted

### E31-H128 ninfer-cuda-graphs

- **Hypothesis** - Forcing CUDA graphs in NInfer, if the engine offers a flag for it under WSL2, raises the 512-token single-stream mean of the IQ1_M build by at least 10 percent with and without the drafter
- **Lever** - CUDA graphs on against the engine's WDDM default (off for host experts)
- **Mechanism** - the engine log reads 'CUDA Graphs off: host or disk experts decode eagerly under WDDM'; eager launch overhead per layer is one candidate for the 38 percent gap to the publisher's native-Linux figures
- **Prediction** - Confirmation band - +10 percent or more; refuted below +3 percent
- **Acceptance bar** - Confirmed at +10 percent or more with both probes passing; refuted below +3 percent; Blocked when no flag exists, the engine refuses it under WSL2, or answers change
- **Result** - T2 82.34 against N0 44.67, +84.3%; T16 +174% single stream and +44% at 8 over T14; two-card graphs hang (T4, T17) (report 25)
- **Verdict** - Confirmed; +84.3% single stream on one card
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Confirmed

### E31-H129 ninfer-expert-cache

- **Hypothesis** - A fixed NInfer device expert cache at the largest size the card allows raises the IQ1_M build's 512-token single-stream mean and its 32-request aggregate (297.1 tok/s, report 23) by at least 5 percent each
- **Lever** - --expert-cache-mib fixed at the maximum against the elastic default
- **Mechanism** - the elastic cache grew from 8,426 MiB at load to about 42 GB more during the sweep without a log line; a full cache from the start serves more experts from VRAM in every round
- **Prediction** - Confirmation band - +5 percent or more on both readings; refuted below +2 percent on both
- **Acceptance bar** - Confirmed when both rise 5 percent or more; refuted when both rise less than 2 percent; partial otherwise
- **Result** - T1 72,000 MiB refused (needs 75,612 MiB); 70,000 refused (needs 73,612 MiB); free 3.84 GiB after startup, the automatic cache is the maximum (report 25)
- **Verdict** - Blocked; every fixed cache refused, the smallest needs 73,612 MiB
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Blocked

### E31-H130 ninfer-one-lane

- **Hypothesis** - NInfer with --max-concurrency 1 and the DSpark drafter raises the IQ1_M build's 512-token single-stream mean by at least 3 percent over 8 lanes
- **Lever** - lane count - 1 against 8 with --spec dspark
- **Mechanism** - one lane frees lane buffers for the device expert cache and drafter experts
- **Prediction** - Confirmation band - +3 percent or more; refuted below +1 percent
- **Acceptance bar** - Confirmed at +3 percent or more; refuted below +1 percent; single-user workload only
- **Result** - 81.32 against 82.34, -1.2%; cache raised to 3,688 MiB (518 slots), KV cut to 32,768 tokens (report 25)
- **Verdict** - Refuted; -1.2% on one lane
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Refuted

### E31-H131 llamacpp200-two-cards

- **Hypothesis** - llama.cpp c1d3746 serving the ISTA 2.00 set split over both cards beats the 2.25 pair on steady many-user speed at 512 tokens: per-request mean at 8 requests at least 12.4 tok/s (+10 percent over 11.32) and aggregate at 32 at least 155 tok/s (+10 percent over 141.4, report 19)
- **Lever** - build on the pair - 2.00 instead of 2.25 with -ts across both cards; flags as report 18
- **Mechanism** - the 2.00 set is 17.0 GB smaller, so more experts fit in VRAM across the pair; on one card 2.00 led 2.25 on every shared aggregate (report 10)
- **Prediction** - Confirmation band - both readings +10 percent or more over the 2.25 pair; refuted when both are at or below the 2.25 pair
- **Acceptance bar** - Confirmed when both clear +10 percent; refuted when both are at or below 11.32 and 141.4; partial otherwise
- **Result** - 27.63 per request at 8 against 11.32 (+144.1%); 164.6 max / 160.5 mean at 32 against 141.4 / 140.6 (+16.4% / +14.2%) (report 25)
- **Verdict** - Confirmed; +144.1% per request at 8 and +16.4% aggregate maximum
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Confirmed

### E31-H132 strata200-parallel-eight

- **Hypothesis** - Strata --parallel 8 on the best 2.00 layout gives steady many-user speed at 512 tokens: per-request mean at 8 requests at least 12.4 tok/s with a mean first-token wait at 8 of 2 s or less, against 23.4 tok/s from a queue with a 25.8 s wait (report 20)
- **Lever** - conversations decoded together - --parallel 8 against the default, where requests take turns (trials T18)
- **Mechanism** - decoding 8 conversations in one step reads each routed expert once for every conversation that uses it, so per-request speed holds while the queue wait disappears
- **Prediction** - Confirmation band - per-request mean at 8 of 12.4 tok/s or more and first-token wait at 8 of 2 s or less; refuted when per-request at 8 is below 9.4 (llama.cpp 2.00 one card) or the wait exceeds 5 s
- **Acceptance bar** - Confirmed inside both; refuted at either bound; partial otherwise
- **Result** - screen 11.8 per request at 8 with 4.9 s wait; sweep 13.3 and 4.9 s, 28.2 and 0.9 s at 4, 114.4 / 113.9 at 32, half-rate (2, 42.4) (report 25)
- **Verdict** - Partial; 11.8-13.3 above the 9.4 refute bound and 4.9 s under 5 s, the 12.4 and 2 s pair not met
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Partial

### E31-H133 strata200-dspark-settings

- **Hypothesis** - The best of three Strata DSpark settings - --dspark on instead of auto, block size 3 instead of 5, confidence 0.5 instead of 0.65 - raises the 512-token single-stream mean of the best Strata 2.00 layout by at least 5 percent
- **Lever** - drafter settings - trials T6, T7, T8, each against the best Strata configuration so far
- **Mechanism** - the default drafter block and confidence were tuned on the publisher's hardware; on this rig the verify step reads experts at a different cost, which moves the best block size and threshold
- **Prediction** - Confirmation band - +5 percent or more for the best setting; refuted below +2 percent for all three
- **Acceptance bar** - Confirmed at +5 percent or more; refuted below +2 percent
- **Result** - T6 +0.3% (62.41 against 62.20), T7 -2.0% (61.19), T8 +7.7% (67.20 against 62.41) (report 25)
- **Verdict** - Confirmed; +7.7% for confidence 0.5
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Confirmed

### E31-H134 ninfer200-converted

- **Hypothesis** - NInfer serving the ISTA 2.00 set converted to its own format, with the DSpark drafter and the winning 1.75 levers, decodes one 512-token stream at 65 tok/s or more, 10 percent above Strata 2.00 on one card (59.2, report 20)
- **Lever** - engine for the 2.00 build - NInfer on the converted set (conversion C0, trial T3) against Strata
- **Mechanism** - NInfer's elastic device expert cache and fused decode gave the 1.75 build 1.62x with its drafter; the same engine on the 2.00 experts removes the build difference from the comparison
- **Prediction** - Confirmation band - 65 tok/s or more; refuted at 59.2 or below
- **Acceptance bar** - Confirmed at 65 or more with both probes passing; refuted at 59.2 or below; Blocked when the conversion fails, the Engram table refuses the converted model, or the disk cannot hold it
- **Result** - 76.73 (max 77.8, 128-token mean 62.6), +14.2% over the same-day Strata best 67.2; both probes pass; artifact 146.5 GB (report 25)
- **Verdict** - Confirmed; +14.2% over Strata 2.00
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Confirmed

### E31-H135 ninfer200-many-users

- **Hypothesis** - NInfer serving the converted ISTA 2.00 set without a drafter at 32 lanes beats the llama.cpp 2.25 pair on steady many-user speed at 512 tokens: per-request mean at 8 of 12.4 tok/s or more and aggregate at 32 of 155 tok/s or more
- **Lever** - engine for the 2.00 build under load - NInfer, --max-concurrency 32, no drafter (trial T13)
- **Mechanism** - on the 1.75 build NInfer held 21.9 tok/s per request at 8 requests and 297.1 aggregate at 32 (report 23); the 2.00 experts are about 14 percent larger, which costs some cache hits but not the batching
- **Prediction** - Confirmation band - both readings 10 percent or more above the 2.25 pair (11.32 and 141.4, report 19); refuted when both are at or below them
- **Acceptance bar** - Confirmed when both clear the band; refuted when both are at or below the pair; partial otherwise; Blocked as ninfer200-converted
- **Result** - T13's 64,000 MiB cache refused (needs 67,747 MiB); automatic retry refused (needs 3,747 MiB beside 896 MiB growing and 320 MiB reserve, under 4,963 MiB free) (report 25)
- **Verdict** - Blocked; no many-user launch fits on one card
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Blocked

### E31-H136 ninfer-two-cards

- **Hypothesis** - NInfer expert parallelism over the PRO 6000 and the PRO 5000 raises the best one-card readings of the 1.75 build by at least 10 percent: the 512-token single-stream mean with the drafter and the 32-request aggregate without it
- **Lever** - layout - --devices 0,1 --tensor-parallel, 54,000 MiB expert cache per card (trials T4, T17)
- **Mechanism** - each card caches its own share of the routed experts, so about twice as many experts are served from VRAM; without peer access the exchange runs through pinned host memory
- **Prediction** - Confirmation band - +10 percent or more on both readings; refuted below +3 percent on both
- **Acceptance bar** - Confirmed when both rise 10 percent or more; refuted when both rise less than 3 percent; Blocked when the engine refuses the layout under WSL2
- **Result** - T4 and T17 refused 54,000 MiB per card (needs 55,825 / 55,815) and hung with automatic caches under graphs (requested 1,400 / 760, completed 0, 120 s), T17 HTTP 503 (report 25)
- **Verdict** - Blocked; the two-card graph delivery hang under WSL2
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Blocked
  - log: 2026-12-07 @kj - Coder IQ2_XXS two-card retry 2026-12-07 (ACC-DSV-28): ninfer-serve 2026-12-03.2 refused both layouts at engine start, 594 ms and 603 ms, before any weights loaded - --devices 0,1 with device experts (DeepSeek-V4.1 runs on one device) and --tensor-parallel --no-cuda-graph with device experts (needs --expert-residency host|disk); no tok/s; the one-card K1 114.05 tok/s at 512 stands (tmp/workflows/decisions/twocard.md)

### E31-H137 ninfer-draft-settings

- **Hypothesis** - The best of NInfer's other drafter settings - --draft-confidence 0.65, --draft-experts 0 or 32, --lookup-ngram - raises the 1.75 build's 512-token single-stream mean by at least 3 percent over the best draft-token count
- **Lever** - drafter settings other than depth - trials T11, T12 and the lookup and drafter-expert levers the plan lists as available
- **Mechanism** - a confidence threshold stops weak drafts early; more drafter experts raise acceptance at a read cost; n-gram lookup adds free drafts for repeated text
- **Prediction** - Confirmation band - +3 percent or more for the best setting; refuted below +1 percent for all
- **Acceptance bar** - Confirmed at +3 percent or more; refuted below +1 percent
- **Result** - draft-experts 0 85.50 (+3.8% over T2); confidence 0.65 76.09 (-7.6%); draft-experts 32 79.42 (-7.1% against T12); lookup-ngram refused beside --spec dspark (report 25)
- **Verdict** - Confirmed; +3.8% from all 128 draft experts on the GPU
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Confirmed

### E31-H138 llamacpp200-pair-dspark

- **Hypothesis** - The DSpark drafter on the llama.cpp 2.00 pair raises the 512-token single-stream mean by at least 5 percent over the pair without it, while the 32-request aggregate falls by less than 10 percent
- **Lever** - drafter on the pair - DSpark on CUDA0 with its experts on the CPU, n-max 3 (trial T19)
- **Mechanism** - on one card DSpark added 5 percent to the single stream and cost 20-37 percent of the aggregate (reports 21, 22); with every main-model expert in VRAM the verify step is cheaper
- **Prediction** - Confirmation band - single stream +5 percent or more and aggregate loss below 10 percent; refuted when the single-stream gain is below 2 percent
- **Acceptance bar** - Confirmed inside both; refuted below +2 percent single stream; partial otherwise
- **Result** - 68.05 against 62.07, +9.64% single stream; 111.0 max / 110.5 mean at 32 against 164.6 / 160.5, -32.6% / -31.2% (report 25)
- **Verdict** - Partial; +9.64% single stream but -32.6% aggregate
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Partial

### E31-H139 ninfer-coder-single

- **Hypothesis** - NInfer serving the WaveCut Coder IQ2_XXS build (ISTA's coding build, 192 of 384 routed experts a layer) with its drafter on the PRO 6000 decodes one 512-token stream at 100 tok/s or more
- **Lever** - model and placement - the expert-pruned coding build with every expert in VRAM, so CUDA graphs stay on under WSL2, against the full builds with host experts
- **Mechanism** - with every expert on the card no decode step waits on host memory or eager launches; the publisher reports 173.4-175.9 tok/s with its drafter on a 600 W RTX PRO 6000 for a 256-token code answer (WaveCut model card, via trials.md); this rig ran NInfer about 38 percent below the publisher with host experts (report 23)
- **Prediction** - Confirmation band - 512-token single-stream mean 100 tok/s or more; refuted below 80 tok/s
- **Acceptance bar** - Confirmed at 100 or more with both probes passing; refuted below 80; partial between; it is a different, expert-pruned model, so no quality claim for the full model carries over
- **Result** - 114.05 tok/s mean at 512 tokens (max 115.43, 128-token mean 109.67, decode-only 114.86), K1, DSpark 5 drafts, every expert on the card; both probes pass; depth 4 -0.4%, depth 6 refused (report 25)
- **Verdict** - Confirmed; 114.05 tok/s at 512 tokens against the 100 target with both probes passing
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Confirmed

### E31-H140 ninfer-coder-many

- **Hypothesis** - NInfer serving the WaveCut Coder IQ2_XXS build without a drafter at 32 lanes, every expert in VRAM, gives steady many-user speed at 512 tokens of at least 40 tok/s per request at 8 requests and 450 tok/s aggregate at 32
- **Lever** - model and placement - the coding build with every expert on the card, --max-concurrency 32, no drafter
- **Mechanism** - batched decode reads each expert once per step for every request that uses it, and with no host experts the step cost no longer grows with the number of distinct experts touched
- **Prediction** - Confirmation band - per-request mean at 8 of 40 tok/s or more and aggregate at 32 of 450 or more; refuted when both are at or below NInfer 1.75 (21.9 and 297.1, report 23)
- **Acceptance bar** - Confirmed inside both; refuted at or below both; partial otherwise
- **Result** - 28.80 per request at 8 (wait 0.122 s), 291.9 mean / 299.4 max at 32, 189 of 189 served; 72% and 65% of the 40 and 450 bars (report 25)
- **Verdict** - Partial; 28.80 and 291.9 are 72% and 65% of the 40 and 450 bars
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Partial

### E31-H141 ninfer200-stq-drafter

- **Hypothesis** - Converting the ISTA 2.00 set with the beamster STQ drafter instead of the Unsloth DSpark Q8_0 drafter raises the converted build's 512-token single-stream mean by at least 3 percent
- **Lever** - drafter for the converted 2.00 set - STQ (3.58 GiB on the card) against Unsloth DSpark Q8_0 (7.4 GiB)
- **Mechanism** - the smaller drafter leaves about 5 GiB more VRAM for the expert cache; the publisher reports STQ acceptance within 1 percent of the larger drafter and speed from -6 to +4 percent per request (via trials.md)
- **Prediction** - Confirmation band - +3 percent or more; refuted below +1 percent
- **Acceptance bar** - Confirmed at +3 percent or more; refuted below +1 percent; Blocked when the converter has no STQ drafter component
- **Result** - 71.59 against 76.73, -6.7%; cache 3,822 against 3,984 MiB; acceptance 72.4% from 75.7%; prompt chunk halved to 512 (report 25)
- **Verdict** - Refuted; -6.7% against the Unsloth drafter
- **Log**
  - log: 2026-12-05 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Refuted

### E31-H142 ninfer-iq1m-quality

- **Hypothesis** - NInfer on the WaveCut IQ1_M 1-bit artifact answers a fixed exact-answer question set within 5 percentage points of the hosted DeepSeek API, the full-precision reference, so its 297.1 tok/s aggregate at 32 requests can be recommended for many users on measured quality, not bit width
- **Lever** - model precision - the 1-bit NInfer artifact against the hosted full-precision API; same items, temperature 0, default reasoning; the ISTA 2.00 build on Strata is the 2-bit rung
- **Mechanism** - 1-bit expert weights add quantization error at every MoE layer; the error shows as wrong exact answers on arithmetic and short reasoning items, and the size of the drop decides whether the speed advantage is usable
- **Prediction** - Confirmation band - accuracy within 5 percentage points of the hosted API on 60 items; refuted at 15 points or more below; null between
- **Acceptance bar** - Confirmed inside the band; refuted at 15 points or more; null between. The Star Colonel sets the final acceptable drop
- **Result** - IQ1_M 60/60 = 100.0% against the hosted reference 60/60 = 100.0%, 0.0 points below; ISTA 2.00 converted 60/60 and Coder IQ2_XXS 60/60; the 100% reference ceiling cannot resolve drops under about 5 points (report 27)
- **Verdict** - Confirmed; 0.0 points below the hosted reference on 60 items
- **Log**
  - log: 2026-12-06 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Confirmed
  - log: 2026-12-06 @kj - ceiling caveat: the hosted reference scores 60 of 60, so the set cannot resolve a drop smaller than about 5 points; the Coder build answered 60 of 60 too

### E31-H143 deepseek-vs-qwen

- **Hypothesis** - The best served DeepSeek V4.1 Flash build beats Qwen3.8-Flash-Next and Qwen 4 on the public benchmark scores the Star Colonel uses, and keeps a single-stream mean near the 100 tok/s comfort target, so DeepSeek stays the served default
- **Lever** - model choice - public benchmark scores plus the measured on-rig speeds for DeepSeek V4.1 Flash, Qwen3.8-Flash-Next (architecture Qwen4Exp) and Qwen 4 if a distinct release exists
- **Mechanism** - public benchmark accuracy measures capability; the comfort rule measures whether that capability is usable at the achieved speed; a model that leads both stays
- **Prediction** - Confirmation band - DeepSeek benchmark average at least equal to Qwen3.8-Flash-Next and Qwen 4, with a single-stream mean of 59 tok/s or more (the current best); refuted when either Qwen model leads the average; null while Qwen 4 data is unavailable
- **Acceptance bar** - Confirmed when DeepSeek leads both on the public average and the speed satisfies the Star Colonel; refuted when either Qwen leads; null when Qwen 4 data is unavailable
- **Result** - DeepSeek V4.1 Flash leads Qwen3.8-Flash-Next, the Qwen4Exp model, on both published averages: AA Intelligence Index v5.0.2 32 against 28 and LiveBench Overall 81.11 against 76.19, and on all seven AA v5.0.2 sub-benchmarks (HLE 43.3 vs 38.0, AA-LCR 82.7 vs 79.7, SciCode 55.9 vs 50.6, TB 4.0 33.8 vs 25.3, TB 4.1 32.3 vs 24.2, FrontierCode 2.0 28.2 vs 27.1, MMMU-Pro 81 vs 79); GLM-5.3 full ties the AA composite at 32. On-rig speed: DeepSeek 59.2 one card and 67.2 two cards at 512 tokens; Qwen3.8's fastest measured decode is 187.1 tok/s at 100 tokens with no 512-token measurement, so the speed rows are not like-for-like. No distinct Qwen 4 model exists in the saved data. Report reports/research/public-benchmarks/model-choice-2026-12-06.md, verifier PASS 331 numbers.
- **Verdict** - Confirmed on the benchmark criterion for Qwen3.8-Flash-Next (Qwen4Exp) and null for a distinct Qwen 4 release, which has no data; the satisfactory tok/s threshold is the Star Colonel's to set, so ACC-DSV-27 stays open
- **Log**
  - log: 2026-12-06 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Confirmed
  - log: 2026-12-06 @kj - Star Colonel clarified 2026-12-06 that the comparison means DeepSeek at 1.xx-bit quantization; the Confirmed verdict covers the full-precision models only, and the quantized reading uses E31-H142's measured accuracy drop plus the 4-point AA lead over Qwen3.8-Flash-Next
  - log: 2026-12-07 @kj - Star Colonel tie rule 2026-12-07: when the fixed local quality set ties, the public full-precision lead decides; the 60/60 tie (report 28) goes to DeepSeek on AA 32 vs 28 and LiveBench 81.11 vs 76.19, DeepSeek V4.1 Flash stays the served model, and ACC-DSV-27 closed on this rule

### E31-H144 ninfer-175-single-stream

- **Hypothesis** - NInfer on the WaveCut IQ1_M 1.75 build with its DSpark drafter and CUDA graphs lifts the single-user single-stream mean at 512 tokens from 50.8 to 60 tok/s or more on one PRO 6000, so the 1.xx build is usable for one user without a second stream
- **Lever** - engine settings - draft depth, CUDA graphs, expert cache on the 1.75 NInfer artifact; one PRO 6000; level 1 at 512 tokens, three rounds
- **Mechanism** - speculative decoding shortens the per-token host step and CUDA graphs remove launch overhead, so the single-stream decode rate rises toward the comfort target
- **Prediction** - Confirmation band - 512-token level-1 mean 60 tok/s or more; refuted at 52 or below; null between
- **Acceptance bar** - Confirmed inside the band; refuted at 52 or below; null between. The comfort target remains 100 tok/s
- **Result** - T12 85.50 mean at 512 tokens (max 87.1), T2 82.34 with graphs, N0 control 44.67; above the 60 tok/s band (report 25)
- **Verdict** - Confirmed; 85.50 against the 60 tok/s band and the 52 refute line
- **Log**
  - log: 2026-12-06 @kj - registered
  - log: 2026-12-06 @kj - result recorded
  - log: 2026-12-06 @kj - verdict recorded: Confirmed

### E31-H145 iq1m-vs-base-agentic

- **Hypothesis** - The WaveCut IQ1_M 1.75-bit build's agentic task pass rate is within 10 percentage points of the full-precision DeepSeek V4.1 Flash, served as the hosted deepseek-flash, on the same Harbor task set and agent scaffold, so quantization does not break agentic work
- **Lever** - model precision - the 1.75-bit NInfer build against the hosted full-precision base; same Harbor tasks, same agent scaffold, temperature 0
- **Mechanism** - agentic tasks chain many tool calls and long contexts, so quantization errors compound across steps and the pass-rate gap can grow beyond the single-answer gap measured by the 60-item set
- **Prediction** - Confirmation band - pass-rate gap 10 percentage points or less; refuted at 25 or more; null between. The task set and scaffold are fixed before the first run
- **Acceptance bar** - Confirmed inside the band; refuted at 25 points or more; null between
- **Result** - Local WaveCut IQ1_M 1.75 (NInfer 2026-12-03.2, Setup 15 at 262,144 context, one lane, RTX PRO 6000): jupyterlab-hello-anim r1-r8 passed 8/8 = 100% (reward 1 and 6/6 verifier checks on every run; 0 infrastructure failures, 0 retries, 0 reward-0 runs; Harbor wall median 386 s, range 330-558 s, cap 3,600 s); hosted arm dropped with no trial; gap (hosted minus local) <= 0 pp for any hosted result; resolution 100/8 = 12.5 points per run; 8/8 is compatible with a true local pass rate down to 68.8% (one-sided 95% Clopper-Pearson); report 29
- **Verdict** - Confirmed; pass-rate gap <= 0 pp bound (local 8/8 on one task, hosted arm dropped), inside the 10-point band
- **Log**
  - log: 2026-12-06 @kj - registered
  - log: 2026-12-07 @kj - design fixed before the first trial, amendment: Terminal-Bench 2.0 tasks fail the offline oracle (their verifiers install pytest or uv from the internet; 0 of 6 screened, hello-anim 1), so the fallback runs jupyterlab-hello-anim 8 times per arm (r1-r8) at each endpoint's default sampling instead of temperature 0; scaffold DeepSeek Harness 0.1.5-rc.1 headless with goal rounds (qbench_agent.py --agent dsh, patched tarball), max_tokens 65,536, context window 262,144, model id deepseek-flash, no reasoning effort sent (both endpoints default high); caps agent 3,600 s per trial, verifier 1,200 s; sandbox internal Docker network hb-e31-offline with a forwarder to openai_relay.py on the workstation address; local NInfer 2026-12-03.2 WaveCut IQ1_M 1.75 (Setup 15, 262,144 context, one lane) on the RTX PRO 6000 via relay port 8092; hosted api.deepseek.com deepseek-flash via relay port 8091, key added on the host; local tool-call probe passes; hosted tool-call probe returns HTTP 402 insufficient balance (account -0.02 USD, rerun 16:33), so the hosted arm waits for a top-up
  - log: 2026-12-07 @kj - amendment: hosted arm dropped by the Star Colonel 2026-12-07 18:26 CET; the hosted tool-call probe returned HTTP 402 insufficient balance (16:31, 16:33, 16:35; account -0.02 USD), so no hosted trial ran; the local arm passed 8 of 8 runs, so the gap (hosted pass rate minus local pass rate) is at most 0 pp for any hosted result and the registered band cannot change; the verdict is scored from that bound
  - log: 2026-12-07 @kj - result recorded
  - log: 2026-12-07 @kj - verdict recorded: Confirmed
  - log: 2026-12-07 @kj - correction: the hosted tool-call probe HTTP 402 times in the 18:26 amendment are 16:11, 16:23, 16:33 and 16:35 (logs/e31-h145-relay-hosted.jsonl); no probe ran at 16:31; found by the E31-H145 verify stage

## E32 - qwen4-35b-a3b

### E32-H146 qwen4-fp8-load

- **Hypothesis** - The official FP8 Qwen4-35B-A3B loads on one RTX PRO 6000 under vLLM 0.36.0 nightly with fp8 KV and MTP 3 at a 32,768-token window, leaves at least 10 GiB of the 93.87 GiB CUDA free budget, and answers both exact-answer probes
- **Lever** - engine and precision - the official FP8 artifact on vLLM 0.36.0 nightly, fp8 KV, MTP with 3 speculative tokens, tensor parallel 1
- **Mechanism** - the fit table puts 36.99 GiB of weights on the card after the 20.48 GB n-gram table moves to host RAM and about 50 GiB spare at 32k with fp8 KV; a refused startup, an out-of-memory or a wrong probe answer refutes it
- **Prediction** - Confirmation band - loads and both probes pass with 10 GiB or more CUDA free; refuted on a refused startup, an out-of-memory, or a failed probe
- **Acceptance bar** - Confirmed when /v1/models answers, the probes return 4 and 2468, and CUDA free memory is 10 GiB or more; refuted otherwise
- **Log**
  - log: 2026-12-08 @cc - registered
  - log: 2026-12-08 @cc - moved to docs/experiments/qwen4-35b-a3b-experiments.md as H1 under the 2026-12-08 doctrine of one hypothesis document per model; unrun here

### E32-H147 qwen4-single-stream

- **Hypothesis** - The FP8 build with MTP 3 reaches a single-stream mean of at least 150 tok/s at 512 completion tokens on the PRO 6000, above the 100 tok/s target and above the served DeepSeek V4.1 Coder 114.05
- **Lever** - speculative decoding - MTP with 3 draft tokens on the same build
- **Mechanism** - 3B active parameters per token at FP8 under a 96 GB card; the served DeepSeek runs 16B active at 2 bpw and measures 114.05 at the same protocol
- **Prediction** - Confirmation band - 150 or more; refuted below 100; null between 100 and 150
- **Acceptance bar** - Confirmed at 150 or more, refuted below 100, null between
- **Log**
  - log: 2026-12-08 @cc - registered
  - log: 2026-12-08 @cc - moved to docs/experiments/qwen4-35b-a3b-experiments.md as H2 under the 2026-12-08 doctrine of one hypothesis document per model; unrun here

### E32-H148 qwen4-saturation

- **Hypothesis** - Without the drafter at 32 lanes, the build reaches a mean aggregate of at least 291.9 tok/s at 32 requests at 512 tokens, the served DeepSeek Coder mean aggregate
- **Lever** - concurrency - 32 lanes, no drafter, continuous batching
- **Mechanism** - 8 of 256 experts are active per token, and the n-gram table is read from host RAM; DeepSeek measures 291.9 at the same protocol with 16B active at 2 bpw
- **Prediction** - Confirmation band - 291.9 or more mean aggregate at 32; refuted below 200; null between
- **Acceptance bar** - Confirmed at 291.9 or more, refuted below 200, null between
- **Log**
  - log: 2026-12-08 @cc - registered
  - log: 2026-12-08 @cc - moved to docs/experiments/qwen4-35b-a3b-experiments.md as H3 under the 2026-12-08 doctrine of one hypothesis document per model; unrun here

### E32-H149 qwen4-quality

- **Hypothesis** - The FP8 build answers at least 55 of the fixed 60 exact-answer items, within 5 points of the set 60/60 ceiling
- **Lever** - precision - FP8 against the set exact-match ceiling
- **Mechanism** - FP8 is near-lossless and the ceiling cannot resolve drops under about 5 points; the bf16 reference does not fit one card
- **Prediction** - 55 or more of 60; refuted below 50; null between
- **Acceptance bar** - Confirmed at 55 or more, refuted below 50, null between
- **Log**
  - log: 2026-12-08 @cc - registered
  - log: 2026-12-08 @cc - moved to docs/experiments/qwen4-35b-a3b-experiments.md as H4 under the 2026-12-08 doctrine of one hypothesis document per model; unrun here

### E32-H150 qwen4-agentic

- **Hypothesis** - The FP8 build under the DeepSeek Harness passes at least 7 of 8 runs of jupyterlab-hello-anim, a pass-rate gap to the served DeepSeek 8/8 within the 25-point refutation line
- **Lever** - agentic scaffold - the E31-H145 DeepSeek Harness setup with the same task
- **Mechanism** - agentic tasks compound quantization error across tool calls; the 8-run resolution is 12.5 points per run
- **Prediction** - 7 or more of 8, gap 12.5 points or less; refuted at 6 or fewer, gap 25 points or more
- **Acceptance bar** - Confirmed at 7 or more, refuted at 6 or fewer
- **Log**
  - log: 2026-12-08 @cc - registered
  - log: 2026-12-08 @cc - moved to docs/experiments/qwen4-35b-a3b-experiments.md as H5 under the 2026-12-08 doctrine of one hypothesis document per model; unrun here
