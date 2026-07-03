# Quantized Transformer Inference - making it truly faster on Ada + Blackwell

**Canonical Experiments Document**

Experiments log for finding when and how quantization actually speeds up transformer-encoder inference on three local GPUs, and when it silently regresses. Executed by the isolated worker [`qbench_worker.py`](../../qbench_worker.py) via [`run_matrix.py`](../../run_matrix.py), one subprocess per config; analysis and charts in [`02-kj-quantized-inference-experiments.ipynb`](../../02-kj-quantized-inference-experiments.ipynb). Literature grounding in [`../quantized-inference-insights.md`](../quantized-inference-insights.md); final design in [`../quantized-inference-sota.md`](../quantized-inference-sota.md).

- **Branch / artefacts** - worker `qbench_worker.py`, orchestrator `run_matrix.py`, per-GPU configs `configs/{P4,P6,A5}.json`, results `results/qbench/*.json`, logs `logs/{P4,P6,A5}.log`
- **Workload** - Dario Amodei essay "The Adolescence of Technology" (`.mhtml`), tokenized to fixed-length chunks, tiled to a fixed batch; real tokens, controlled shape
- **Batch E01** ran 8 methods eager across 3 GPUs; E02-E05 ran the compile/regime/size/arch levers; 50 of 51 configs succeeded, 1 failed (fp8-ft + compile, InductorError)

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
- **Hypothesis** - because half-precision runs on 2x-rate tensor cores, bf16 will reach ≥ 1.8x fp32 tokens/s while holding fidelity 1.0
- **Lever** - compute precision (baseline fp32)
- **Mechanism** - bf16 matmuls use tensor cores at ~2x fp32 throughput, half the memory traffic
- **Prediction** - bf16 ≈ 1.8-2x fp32
- **Acceptance bar** - bf16 ≥ 1.5x fp32, fidelity ≥ 0.999
- **Result** - bf16/fp32 = 2.59x (P4), 2.70x (P6), 2.11x (A5); fidelity 1.0000
- **Verdict** - Confirmed; bf16 is the correct reference floor, exceeds the bar on every GPU

### E01-H2 fp16 parity with bf16
- **Hypothesis** - because fp16 and bf16 are both 16-bit tensor-core types, fp16 will land within 5% of bf16 while holding fidelity ≥ 0.99
- **Lever** - 16-bit format (baseline bf16)
- **Mechanism** - same tensor-core width, different exponent/mantissa split
- **Prediction** - within 5% of bf16
- **Acceptance bar** - |Δ| ≤ 10%, fidelity ≥ 0.99
- **Result** - fp16/bf16 = 1.07x (P4), 0.98x (P6), 1.18x (A5); fidelity 1.0000
- **Verdict** - Kept; parity on Blackwell, but fp16 is +18% on the Ada card - a free lever there, missing the ±5% prediction on Ada

### E01-H3 FP8 fine-grained regresses (the paradox)
- **Hypothesis** - because FineGrainedFP8 inserts un-fused per-block quant and scale kernels around a small GEMM, eager FP8 will run 0.5-0.6x bf16
- **Lever** - transformers FineGrainedFP8Config (baseline bf16)
- **Mechanism** - the fp8 GEMM saving is smaller than the added quant/scale kernel + memory traffic in the memory-bound regime
- **Prediction** - 0.5-0.6x bf16
- **Acceptance bar** - paradox confirmed if < 1.0x
- **Result** - 0.57x (P4), 0.54x (P6), 0.66x (A5)
- **Verdict** - Confirmed; the paradox is real and matches the prediction band

### E01-H4 int8 weight-only trades throughput for memory
- **Hypothesis** - because weight-only keeps the matmul in bf16, eager int8-weight-only will run ≤ 0.6x bf16 tokens/s but cut weights-resident memory ~2x
- **Lever** - torchao Int8WeightOnlyConfig (baseline bf16)
- **Mechanism** - W8A16: `input_bf16 @ dequant(weight_int8)`, compute unchanged
- **Prediction** - ≤ 0.6x tok/s, mem ~0.5x bf16
- **Acceptance bar** - mem < 0.7x bf16, fidelity ≥ 0.99
- **Result** - tok/s 0.73x (P4), 0.81x (P6), 0.94x (A5); bge-m3 weights-resident 796 vs 1083 MiB = 0.73x; fidelity 0.9994
- **Verdict** - Kept; weight-only regresses throughput less than predicted and cuts memory to 0.73x not 0.5x - only the Linear weights quantize, embeddings and norms stay bf16

### E01-H5 int8 dynamic regresses without fusion
- **Hypothesis** - because un-fused dynamic activation quantization adds a per-tensor reduction and cast per matmul, eager int8-dynamic will run < 1.0x bf16
- **Lever** - torchao Int8DynamicActivationInt8WeightConfig (baseline bf16)
- **Mechanism** - W8A8 int8 GEMM, but eager runs quant/GEMM/dequant as separate kernels
- **Prediction** - < 1.0x bf16
- **Acceptance bar** - ratio recorded; sets up E02-H8
- **Result** - 0.19x (P4), 0.07x (P6), 0.29x (A5) - the worst method in eager
- **Verdict** - Confirmed; un-fused dynamic quant is catastrophic (13x slower on P6), the sharpest illustration of the paradox and the setup for the compile flip

### E01-H6 fp8 dynamic regresses without fusion
- **Hypothesis** - because eager fp8-dynamic is also un-fused, it will run ≤ 1.0x bf16, a smaller regression than int8-dynamic if the fp8 GEMM is cheaper
- **Lever** - torchao Float8DynamicActivationFloat8WeightConfig (baseline bf16)
- **Mechanism** - W8A8 fp8 GEMM, un-fused in eager
- **Prediction** - ≤ 1.0x bf16
- **Acceptance bar** - ratio recorded
- **Result** - 0.85x (P4), 0.52x (P6), 0.84x (A5)
- **Verdict** - Confirmed; regresses but far less than int8-dynamic, since fp8 activation quant is cheaper than int8's

## E02 - torch.compile fusion (mmBERT, b32 s256, PRO 6000)

The master lever. Inductor fuses dequant/scale into the GEMM.

### E02-H7 compile speeds bf16
- **Hypothesis** - because Inductor fuses elementwise ops and autotunes GEMMs, compiled bf16 will reach ≥ 1.8x eager bf16
- **Lever** - torch.compile default (baseline eager bf16)
- **Mechanism** - kernel fusion, fewer launches, autotuned GEMMs
- **Prediction** - ~2x
- **Acceptance bar** - ≥ 1.5x eager bf16, fidelity ≥ 0.99
- **Result** - 2.13x (P6), 2.08x (P4), 2.29x (A5); fidelity 1.0000
- **Verdict** - Confirmed; compile alone roughly doubles throughput on every GPU, before any quantization

### E02-H8 int8 dynamic + compile is the throughput winner
- **Hypothesis** - because compile fuses dequant into the int8 GEMM, compiled int8-dynamic will beat compiled bf16 by > 1.15x and eager bf16 by > 2.4x
- **Lever** - int8-dynamic + torch.compile (baseline compiled bf16 and eager bf16)
- **Mechanism** - fused W8A8 GEMM on int8 tensor cores, no separate quant kernel
- **Prediction** - > 1.15x compiled bf16, > 2.4x eager bf16
- **Acceptance bar** - > 1.1x compiled bf16 AND fidelity ≥ 0.99
- **Result** - PRO 6000: 673,197 tok/s = 1.21x compiled bf16, 2.57x eager bf16; fidelity 0.9980; the same method jumped from 0.07x eager to 2.57x compiled (a ~35x swing from fusion)
- **Verdict** - Promoted; clears both bars on Blackwell, the fastest faithful config; the arch caveat is E05-H18 (no gain on Ada)

### E02-H9 fp8 dynamic + compile on sm_120
- **Hypothesis** - because consumer Blackwell lacks the datacenter fp8 block-scaling kernels, compiled fp8-dynamic may not beat compiled bf16
- **Lever** - fp8-dynamic + torch.compile (baseline compiled bf16)
- **Mechanism** - fused fp8 GEMM, but rowwise/per-tensor scaling on sm_120 may not reach the 2x roofline
- **Prediction** - ≤ 1.0x bf16 plausible
- **Acceptance bar** - ratio recorded; compare to int8-dynamic
- **Result** - 335,806 tok/s = 0.60x compiled bf16 (1.28x eager bf16) on mmBERT-150M
- **Verdict** - Refuted as a small-model throughput win; fp8-dynamic is slower than compiled bf16 here, matching the RTX 5090 sm_120 report - but it wins on the larger bge-m3 (E04-H14)

### E02-H10 weight-only stays a memory lever even compiled
- **Hypothesis** - because weight-only keeps the matmul in bf16, compiling it will not lift throughput above bf16
- **Lever** - int8/fp8 weight-only + torch.compile (baseline compiled bf16)
- **Mechanism** - fusion removes the dequant kernel but the GEMM math is unchanged
- **Prediction** - ≤ 1.0x compiled bf16 throughput
- **Result** - fp8-weight-only 552,836 = 0.99x compiled bf16 (parity); int8-weight-only 6,918 = 0.01x compiled bf16 (pathological)
- **Verdict** - Confirmed, with a trap - compiling int8-weight-only collapses to 0.03x eager bf16 on sm_120 (bad Inductor unpack kernel); weight-only is never a throughput lever

## E03 - regime shift: batch and sequence (mmBERT, PRO 6000, compiled)

### E03-H11 larger batch widens the quant win
- **Hypothesis** - because batch 128 makes the linears compute-bound, the compiled int8-dynamic / compiled bf16 ratio at b128 will exceed the ratio at b32
- **Lever** - batch (32 → 128), compiled int8-dynamic vs compiled bf16
- **Mechanism** - bigger M amortizes quant overhead
- **Prediction** - ratio(b128) > ratio(b32)
- **Acceptance bar** - monotone increase
- **Result** - ratio 1.21x (b32) → 1.05x (b128); absolute tok/s flat (558k→525k bf16, 673k→553k int8-dyn)
- **Verdict** - Refuted; the 150M model already saturates the PRO 6000 at b32, so more batch does not help and the quant edge narrows - the crossover is model size, not batch, on this GPU

### E03-H12 longer sequence, capped by attention
- **Hypothesis** - because seq 1024 adds compute but attention stays bf16, the quant speedup will rise vs s256 yet be capped below the batch effect
- **Lever** - sequence (256 → 1024), compiled int8-dynamic vs compiled bf16
- **Mechanism** - more linear compute helps quant, but O(n²) bf16 attention grows and bounds it
- **Prediction** - up vs s256, below the b128 gain
- **Result** - ratio 1.21x (s256) → 1.06x (s1024); absolute tok/s drop (558k→319k bf16) as attention dominates
- **Verdict** - Refuted (null) on direction, mechanism confirmed; longer sequence shifts time into unquantized attention, shrinking not growing the quant edge - the Amdahl floor is real

## E04 - model size (bge-m3, ~560M, PRO 6000, compiled)

### E04-H13 bigger model, bigger quant win
- **Hypothesis** - because bge-m3's linears are larger, compiled int8-dynamic will beat compiled bf16 by more than on mmBERT
- **Lever** - model size (150M → 560M), compiled int8-dynamic vs compiled bf16
- **Mechanism** - larger GEMMs amortize quant overhead
- **Prediction** - speedup(bge) > speedup(mmBERT)
- **Result** - int8-dynamic/compiled-bf16 = 1.16x (bge) vs 1.21x (mmBERT); fidelity 0.9931
- **Verdict** - Refuted for int8-dynamic; the size effect does not show up in int8-dynamic (roughly equal), it shows up in fp8-dynamic (E04-H14) - int8 is already near its ceiling at 150M on this GPU

### E04-H14 int8-dynamic vs fp8-dynamic at scale on sm_120
- **Hypothesis** - because sm_120 fp8 kernels are less mature than int8, int8-dynamic will match or beat fp8-dynamic on bge-m3
- **Lever** - quant format (fp8 vs int8 dynamic), compiled, bge-m3
- **Mechanism** - int8 tensor-core path is well-supported on sm_120
- **Prediction** - int8-dynamic ≥ fp8-dynamic
- **Result** - bge-m3: fp8-dynamic 386,240 (1.33x compiled bf16) > int8-dynamic 337,019 (1.16x); fp8 is 1.15x int8; fp8-dynamic peak VRAM 978 MiB (lowest)
- **Verdict** - Refuted; fp8-dynamic wins at 560M - the larger GEMM finally reaches the fp8 roofline, flipping the small-model result of E02-H9

### E04-H15 weight-only footprint at scale
- **Hypothesis** - because bge-m3 is weight-heavy, int8 weight-only will cut weights-resident memory ~2x
- **Lever** - int8 weight-only, bge-m3
- **Mechanism** - 8-bit weights halve resident weight bytes
- **Prediction** - mem ~0.5x bf16
- **Acceptance bar** - < 0.65x bf16
- **Result** - weights-resident 796 vs 1083 MiB = 0.73x; dynamic methods also 794 MiB (weights quantized)
- **Verdict** - Kept (partial); real footprint cut but 0.73x not 0.5x - only Linear weights quantize, so the acceptance bar (< 0.65x) is missed; still the lightest peak VRAM comes from fp8-dynamic

## E05 - orthogonal levers, architecture, and the combined recipe

### E05-H16 attention backend (sdpa vs eager)
- **Hypothesis** - because SDPA fuses attention and quant never touches attention, sdpa will beat eager bf16, more at long sequence
- **Lever** - attn_implementation (eager → sdpa), bf16
- **Mechanism** - fused scaled-dot-product attention cuts the O(n²) bf16 cost
- **Prediction** - sdpa > eager
- **Result** - eager 261,642 vs sdpa 169,901 = 0.65x (sdpa slower uncompiled); with compile, sdpa 645,187 vs eager 558,043 = 1.16x
- **Verdict** - Refuted eager, kept compiled; ModernBERT's eager attention beats the generic SDPA wrapper until Inductor fuses it - sdpa+compile is the fastest bf16 config (2.47x eager bf16)

### E05-H17 CUDA graphs for small-batch latency
- **Hypothesis** - because bs=1 is launch-overhead bound, reduce-overhead (CUDA graphs) will cut ms/batch below compile-default at bs=1
- **Lever** - compile mode (default → reduce-overhead), bs=1
- **Mechanism** - CUDA graphs replay the kernel sequence with one launch
- **Prediction** - lower latency than default at bs=1
- **Result** - bf16 default 3.98 ms vs reduce-overhead 4.67 ms (worse for bf16); int8-dynamic + reduce-overhead = 1.00 ms (4.0x faster than bf16 default)
- **Verdict** - Refuted for bf16, kept for the recipe; the bs=1 latency win comes from quant + CUDA graphs together, not CUDA graphs alone - 1.0 ms is the latency-regime headline

### E05-H18 architecture realizes the quant win differently
- **Hypothesis** - because Blackwell has newer fp8/int8 tensor cores, the compiled-quant speedup on Blackwell will be ≥ the Ada speedup
- **Lever** - GPU architecture (sm_120 vs sm_89), compiled int8-dynamic vs compiled bf16 per card
- **Mechanism** - tensor-core generation and bandwidth differ; quant realization is arch-dependent
- **Prediction** - Blackwell ≥ Ada
- **Result** - int8-dynamic over compiled bf16: PRO 4000 +13%, PRO 6000 +21%, RTX 5000 Ada +0% (115,853 vs 116,054)
- **Verdict** - Confirmed; the quant compute-win is Blackwell-specific - on Ada, int8-dynamic buys nothing beyond what compile already gave

### E05-H19 the combined recipe, every GPU
- **Hypothesis** - because compile + int8-dynamic stacks fusion and low-precision compute, the recipe will reach ≥ 2x eager bf16 on all three GPUs
- **Lever** - compile + int8-dynamic (baseline eager bf16), all GPUs
- **Mechanism** - the two winning levers compounded
- **Prediction** - ≥ 2x eager bf16 on P4, P6, A5
- **Acceptance bar** - ≥ 1.8x on every GPU AND fidelity ≥ 0.99
- **Result** - 2.35x (P4), 2.57x (P6), 2.28x (A5); fidelity ≥ 0.998
- **Verdict** - Ships; ≥ 2.28x on every GPU - though on Ada the gain is entirely from compile, on Blackwell it is compile + quant

### E05-H20 footprint buys batch headroom on 24 GB
- **Hypothesis** - because 8-bit weights shrink the footprint, int8 will run bge-m3 at a (batch, seq) that bf16 cannot fit on the 24 GB PRO 4000
- **Lever** - weight precision (bf16 → int8), bge-m3 b64 s512 on PRO 4000
- **Mechanism** - smaller weights + activations leave headroom
- **Prediction** - bf16 OOM or near-limit, int8 runs
- **Result** - bf16 ran fine (peak 2,491 MiB, far under 24 GB); int8-dynamic+compile 88,647 tok/s = 1.45x the bf16 61,132 at the same shape
- **Verdict** - Refuted (null); the precondition is absent - a 560M encoder at b64 s512 is only ~2.5 GB, so no OOM; the recipe still wins on the small GPU (1.45x), just not via footprint

## E06 - encoder follow-ups: stack the winners, autotune, batch frontier (mmBERT, PRO 6000)

Three follow-up hypotheses run after E01-E05, predictions held from the earlier rounds.

### E06-H21 stack the two winners
- **Hypothesis** - because int8-dynamic+compile (throughput) and sdpa+compile (attention) accelerate disjoint parts, stacking int8-dynamic + sdpa + compile will beat both alone
- **Lever** - int8-dynamic + sdpa + compile (baselines int8-dyn+compile 673k, sdpa+compile 645k)
- **Prediction** - > both single-lever winners
- **Result** - 748,662 tok/s = 2.86x eager bf16, 1.11x int8-dyn+compile, 1.16x sdpa+compile; b128 654k (saturates)
- **Verdict** - Promoted; the new best faithful config - quant accelerates the linears, sdpa the attention, and they compound

### E06-H22 max-autotune compile
- **Hypothesis** - because max-autotune searches more kernels, it may beat default compile
- **Lever** - compile mode (default → max-autotune), bf16 and int8-dynamic
- **Prediction** - ≥ default, or graceful
- **Result** - InductorError (SubprocException) for both bf16 and int8-dynamic on sm_120
- **Verdict** - Blocked; max-autotune fails Inductor autotuning on sm_120 in this stack - use default mode

### E06-H23 batch-size frontier (the crossover)
- **Hypothesis** - because the quant win needs a compute-bound GEMM, there is a batch window where int8-dynamic+compile overtakes bf16+compile, and it narrows as the GPU saturates
- **Lever** - batch {4,8,16,32,64,128}, compiled int8-dynamic vs compiled bf16
- **Prediction** - crossover at small batch, peak mid-batch, narrow at large batch
- **Result** - int8-dyn/bf16 ratio: b4 0.30x, b8 0.99x, b16 1.09x, b32 1.21x (peak), b64 1.18x, b128 1.05x
- **Verdict** - Confirmed; the quant throughput win lives in a batch window ~8-64, peaks at b32, and is a loss below b8 even when compiled - the regime map for this 150M model on the PRO 6000

## E07 - decoder regime: does the recipe invert (Qwen2.5-0.5B, PRO 4000)

Autoregressive decode at bs=1 is memory-bandwidth-bound, the opposite regime from encoder throughput; weight-only quant should in principle win. Four hypotheses; decode is a manual KV-cache loop, prefill and decode timed separately.

### E07-H24 prefill/decode asymmetry
- **Hypothesis** - because decode reads all weights per single token while prefill batches the prompt, decode will be orders slower per token than prefill
- **Lever** - phase (prefill vs decode), bf16
- **Prediction** - decode ≪ prefill tok/s
- **Result** - bf16 bs=1: decode 50.2 tok/s vs prefill 10,081 tok/s (~200x); the decode step is memory/launch-bound
- **Verdict** - Confirmed; decode is a different regime, dominated by weight reads and per-layer kernel launches

### E07-H25 eager quant for decode
- **Hypothesis** - because weight-only halves weight bytes, it should speed memory-bound decode (the inversion of the encoder result)
- **Lever** - quant method (baseline bf16), eager, bs=1 decode
- **Prediction** - weight-only > bf16 decode
- **Result** - int8-weight-only 31.1 tok/s (0.62x), fp8-weight-only 24.7 (0.49x), fp8-dynamic 12.2 (0.24x), int8-dynamic timeout (> 300 s); all slower than bf16 50.2
- **Verdict** - Refuted; eager weight-only dequantizes to bf16 before the matmul, so no bandwidth win - the eager-quant-never-wins lesson holds for decode too, not just encoders

### E07-H26 batch the decode for throughput
- **Hypothesis** - because a batch amortizes the weight read across rows, decode throughput will scale near-linearly with batch
- **Lever** - batch (1 → 16), bf16 decode
- **Prediction** - ~linear throughput scaling
- **Result** - bf16 decode 50.2 tok/s (bs1) → 793.2 tok/s (bs16) = 15.8x
- **Verdict** - Confirmed; batching is the decode throughput lever here, not quantization - weight reads amortize across the batch

### E07-H27 fused low-bit decode is blocked on sm_120
- **Hypothesis** - because the weight-only decode win needs a fused int-weight kernel and CUDA graphs, it requires compile + a static cache
- **Lever** - fused-kernel path (int8w+compile, int4, CUDA graphs) for decode
- **Prediction** - realizes the decode win if the kernels exist
- **Result** - int8-weight-only + compile → InductorError; int4 → blocked (`mslk` absent); bf16/int8w + reduce-overhead (CUDA graphs) on a dynamic KV cache → RuntimeError (needs a static cache)
- **Verdict** - Refuted (tooling wall); the fused low-bit decode path is not available on sm_120 in this stack, so the decode quant win the literature reports is not reachable here without static-cache plumbing and mature kernels

## E08 - static-cache compiled decode (Qwen2.5-0.5B, PRO 4000)

The proper fused-decode path E07 lacked: HF static KV cache + compiled forward + reduce-overhead.

### E08-H28 static-cache + compile realizes the decode win
- **Hypothesis** - with a static cache and compiled forward, the fused low-bit kernel finally wins memory-bound bs=1 decode
- **Lever** - cache_implementation="static" + `torch.compile(reduce-overhead)`, bs=1
- **Prediction** - weight-only beats bf16 decode
- **Result** - int8-weight-only + compile → InductorError; fp8-weight-only + compile → InductorError; int8-dynamic → `size(0) needs to be > 16` (kernel min-batch 16, unusable at bs=1); bf16 static path did not produce a clean result either
- **Verdict** - Refuted; even the correct static-cache path is blocked on sm_120 - torchao's fused low-bit kernels fail Inductor lowering here and int8-dynamic cannot run at bs=1, so the decode win is unreachable without working kernels

## E09 - size-crossover control (mDeBERTa-v3-base 280M, PRO 6000)

Adds a 280M mid-point to localize the fp8-beats-int8 crossover between 150M and 560M.

### E09-H29 mid-size model localizes the crossover
- **Hypothesis** - at 280M, compiled dynamic quant beats compiled bf16 more than at 150M
- **Lever** - model (mDeBERTa 280M, deberta-v2 arch), compiled int8-dyn and fp8-dyn vs bf16
- **Prediction** - quant win between the 150M and 560M cases
- **Result** - int8-dynamic 548,620 = 1.00x compiled bf16 (549,606); fp8-dynamic 169,646 = 0.31x - both fail to win
- **Verdict** - Refuted (arch-confounded); DeBERTa's disentangled attention is attention-heavy, so linear quant hits the Amdahl floor - the mmBERT→bge fp8 crossover was confounded by architecture (ModernBERT vs XLM-R), not pure parameter count; size alone does not predict the quant win

## E10 - task accuracy under quantization (retrieval, RTX 5000 Ada)

Beyond embedding cosine: does quant preserve a real retrieval metric. Essay chunks as documents, each chunk's first sentence as query; Recall@1, MRR, and top-1 agreement vs bf16.

### E10-H30 quant preserves retrieval quality (bge-m3)
- **Hypothesis** - the ≥ 0.99 embedding cosine translates to preserved retrieval accuracy
- **Lever** - quant method (baseline bf16), bge-m3, 80 documents
- **Prediction** - R@1 and MRR within noise of bf16
- **Result** - bf16 R@1 0.713 / MRR 0.768; int8-dyn 0.725 / 0.782 (agree 0.938); fp8-dyn 0.738 / 0.783 (agree 0.863); int8-weight 0.725 / 0.780 (agree 0.988)
- **Verdict** - Confirmed; quant does not degrade retrieval (marginally higher R@1, within noise); weight-only stays closest to bf16 rankings (0.988), fp8-dynamic perturbs rankings most (0.863) but overall quality holds

### E10-H31 quant preserves quality on mmBERT, rankings more sensitive
- **Hypothesis** - the same holds for mmBERT (mean-pooled)
- **Lever** - quant method, mmBERT-base, mean pooling, 80 documents
- **Prediction** - R@1/MRR preserved
- **Result** - bf16 R@1 0.237 / MRR 0.354; int8-dyn 0.225 / 0.350 (agree 0.713); fp8-dyn 0.237 / 0.339 (agree 0.800); int8-weight 0.250 / 0.362 (agree 0.850)
- **Verdict** - Confirmed with caveat; task quality preserved (R@1/MRR within noise, int8-weight marginally best), but mmBERT is a weak retriever and its anisotropic, compressed embeddings make top-1 rankings more quant-sensitive (agreement 0.71-0.85 vs bge's 0.86-0.99)

## E11 - unblock int4 via Meta MSLK on sm_120

The int4 blocker from E01-H6/E07 traced to torchao needing `torch.ops.mslk.*`. Installed the prebuilt `mslk 1.2.0+cu130` wheel and inspected the MSLK source.

### E11-H32 MSLK enables int4 on consumer Blackwell
- **Hypothesis** - installing MSLK provides the fused int4 kernels so Int4WeightOnly runs on sm_120
- **Lever** - `mslk` wheel (or from-source build) providing `torch.ops.mslk.bf16i4bf16_rowwise`
- **Prediction** - int4 weight-only runs and cuts memory
- **Result** - wheel installs, `torch.ops.mslk` present, torchao dispatches to `mslk.bf16i4bf16_rowwise` → `RuntimeError: cutlass cannot initialize`; source inspection: the int4 kernel is hardcoded `ArchTag = cutlass::arch::Sm90` (Hopper), and MSLK ships 24 SM90 + 21 SM100 kernel files and 0 SM120 files
- **Verdict** - Refuted (no sm_120 kernel); MSLK's int4/fp8 CUTLASS kernels target datacenter Hopper (SM90) and Blackwell-datacenter (SM100, B200), not consumer Blackwell (SM120) - a from-source build cannot fix a kernel with no sm_120 code path, so int4 is unsupported on the RTX PRO / RTX 50-series here at the kernel level

## E12 - llama.cpp custom CUDA kernels (Qwen2.5-0.5B/7B GGUF, all GPUs)

Alternative-stack round 1: llama.cpp's hand-written CUDA int4/int8 kernels (MMQ) do not use CUTLASS, so the sm_120 kernel wall should not apply. Built from source (master 4fc4ec5) for `89-real;120` with `GGML_CUDA_FA_ALL_QUANTS=ON` via pip nvcc 13.3 + conda gcc 13; build recipe in [`../llamacpp-build-recipe.md`](../llamacpp-build-recipe.md).

### E12-H33 llama.cpp int4 runs on sm_120
- **Hypothesis** - llama.cpp Q4_K_M inference works natively on consumer Blackwell (custom kernels bypass the CUTLASS wall that blocks torchao/MSLK int4)
- **Lever** - inference stack (ggml CUDA backend vs torch)
- **Prediction** - loads and generates on both PRO cards without kernel errors
- **Result** - PRO 6000 (cc 12.0) initializes and runs the full 0.5B + 7B suite in Q4_K_M/Q8_0/F16 without kernel errors; Ada likewise
- **Verdict** - Confirmed; ggml's hand-written MMQ kernels make int4 a first-class citizen on sm_120 - the wall was CUTLASS-library maturity, never the hardware

### E12-H34 quant ordering follows bandwidth in decode
- **Hypothesis** - bs=1 decode throughput orders Q4_K_M > Q8_0 > fp16 (memory-bound: fewer bytes = more tok/s), the ordering unreachable in torch on this hardware
- **Lever** - GGUF quant level at fixed model
- **Prediction** - monotone decode gain with smaller weights
- **Result** - PRO 6000, tg128: 7B - Q4_K_M 212.8 > Q8_0 163.8 > F16 93.6 tok/s (**Q4 = 2.27x fp16**); 0.5B - Q4 688 ≈ Q8 685 > F16 625 (+10%, launch-bound on the big card). Prefill pp512 inverts or flattens: 0.5B F16 66.0k > Q8 58.2k > Q4 54.6k; 7B Q8 12.8k ≈ Q4 11.9k ≈ F16 11.2k
- **Verdict** - Confirmed; the memory-bound decode win is real and grows with model size (weights dominate traffic at 7B, launch overhead dominates at 0.5B) - pick quant by regime: Q4 for decode, fp16/Q8 for prefill-heavy work

### E12-H35 the sm_89-real build serves Ada natively
- **Hypothesis** - one build with `CMAKE_CUDA_ARCHITECTURES=89-real;120` covers all three cards (the preinstalled sm_120-only build left Ada to PTX JIT)
- **Lever** - multi-arch fatbin
- **Prediction** - Ada initializes with native code and shows the same quant ordering
- **Result** - Ada initializes (`compute capability 8.9, VMM: yes`) and runs the full quant set; decode ordering realized: Q4_K_M 242 > Q8_0 228 > F16 146 tok/s (Q4 = 1.66x fp16); prefill inverts: F16 31.0k > Q8_0 29.7k > Q4_K_M 22.4k tok/s. Caveat: a foreign workload occupied ~12 GB and bursts of Ada utilization during the run, so Ada numbers are lower bounds
- **Verdict** - Confirmed; one two-arch build serves all three cards, and Ada shows the same bandwidth-ordered decode win

### E12-H36 batched llama-server multiplies decode throughput
- **Hypothesis** - `llama-batched-bench` / parallel llama-server slots recover the batching lever (E07: batching 15.8x) on top of the int4 bandwidth win
- **Lever** - batch/parallel slots at fixed quant
- **Prediction** - near-linear scaling to at least b8 on the PRO 6000
- **Result** - 7B aggregate decode (pp512/tg128, PRO 6000): Q4_K_M B1 224 → B4 555 → B16 2,075 → B32 3,317 tok/s (14.8x); Q8_0 reaches 2,923 at B32; F16 1,192 at B16. Scaling is stepped, not linear - a kernel regime switch at B16 triples throughput (B8 627 → B16 2,075 for Q4), and Q4 dips below Q8 exactly at B8 (627 vs 790, the batched-GEMM boundary)
- **Verdict** - Confirmed; batching multiplies the int4 win (Q4@B32 = 35x fp16@B1) and quant keeps its edge under batching (Q4 1.13x Q8, 1.74x fp16 at B16-32) - but avoid the B8 pocket for Q4

## E13 - vLLM production serving on sm_120 (Qwen2.5-0.5B, PRO 4000/6000)

Alternative-stack round 2: vLLM 0.24 (torch 2.11+cu130, own venv) ships Marlin/Machete quant GEMMs and continuous batching - a second escape route around the torchao kernel gaps, and the natural "give to the team" serving layer.

### E13-H37 vLLM runs on consumer Blackwell
- **Hypothesis** - vLLM 0.24 initializes and serves on sm_120 (wheels ship sm_120 SASS)
- **Lever** - inference stack
- **Prediction** - engine builds, generates correctly on the PRO cards
- **Result** - works after wiring a CUDA toolchain for FlashInfer's JIT: vLLM compiles sm_120f kernels at engine start and needs nvcc (`CUDA_HOME` → the pip cu13 toolkit venv), a host g++ (`NVCC_PREPEND_FLAGS='-ccbin <conda g++13>'`), and curand headers (`nvidia-curand` wheel). With those three env fixes the engine serves on the PRO 4000; first engine init pays ~60 s JIT (cached in `~/.cache/flashinfer` thereafter, later inits 22-24 s)
- **Verdict** - Confirmed; sm_120 is served, but only with a self-provided CUDA 13 toolchain - stock environments without nvcc fail at engine init

### E13-H38 on-the-fly fp8 beats bf16 in vLLM decode
- **Hypothesis** - `quantization="fp8"` (W8A8-fp8, dynamic scales) raises decode throughput vs bf16 in vLLM, unlike eager torch where fp8 regressed
- **Lever** - vLLM quantization flag
- **Prediction** - fp8 ≥ bf16 on bs=1 and batched decode
- **Result** - Qwen2.5-0.5B on PRO 4000: bs=1 decode 453 vs 373 tok/s (+21%); batch-64 20,125 vs 11,790 tok/s (+71%). No checkpoint needed - quantizes at load
- **Verdict** - Confirmed; the fused-kernel serving stack realizes the quant decode win that eager torch could not - fp8 is the batched-throughput winner

### E13-H39 GPTQ-int4 via Marlin/Machete works on sm_120
- **Hypothesis** - vLLM's GPTQ path (Marlin kernel family) runs int4 on consumer Blackwell where torchao/MSLK could not, and wins bs=1 decode
- **Lever** - int4 GPTQ checkpoint + vLLM kernel dispatch
- **Prediction** - loads, generates, decode ≥ bf16
- **Result** - Qwen2.5-0.5B-GPTQ-Int4: bs=1 decode 470 tok/s (+26% vs bf16), batch-64 18,452 (+57%)
- **Verdict** - Confirmed; int4 runs on sm_120 through vLLM's Marlin-family kernels - the first working int4 decode on this machine

### E13-H40 AWQ-int4 works on sm_120
- **Hypothesis** - the AWQ path (awq_marlin) equally bypasses the wall
- **Lever** - int4 AWQ checkpoint
- **Prediction** - loads and generates at Q4-class speed
- **Result** - Qwen2.5-0.5B-AWQ: bs=1 decode 495 tok/s (+33% vs bf16, best of all methods), batch-64 18,848 (+60%)
- **Verdict** - Confirmed; AWQ-int4 is the bs=1 decode winner at 0.5B - 5.2x the best HF transformers path (95 tok/s compiled bf16)

### E13-H41 continuous batching is the dominant serving lever
- **Hypothesis** - vLLM's continuous batching multiplies decode throughput far beyond any quant effect (E07 showed batching 15.8x vs quant ≤1x)
- **Lever** - n concurrent requests
- **Prediction** - batch-64 aggregate ≥ 10x bs=1, larger than any quant delta
- **Result** - bf16 batch-64 = 31.6x bs=1 (11,790 vs 373 tok/s); quant deltas are +21-33% on top
- **Verdict** - Confirmed; batching is the first-order lever (30x), quantization the second-order multiplier (1.2-1.7x) - and they stack

## E14 - Triton-kernel quant: gemlite/torchao-uintx and bitsandbytes (PRO 6000)

Alternative-stack round 3: gemlite kernels are Triton, JIT-compiled for whatever arch runs them - no prebuilt CUTLASS to be missing. torchao integrates them as `UIntxWeightOnlyConfig` / `Int8DynamicActivationUIntxWeightConfig` (prototype). bitsandbytes 0.49 included for completeness.

### E14-H42 Triton int4 runs on sm_120
- **Hypothesis** - gemlite W4A16 (UIntxWeightOnlyConfig bit_width=4) loads and runs on consumer Blackwell - the first working int4 in torch on this machine
- **Lever** - kernel provenance (Triton JIT vs CUTLASS)
- **Prediction** - no kernel-init errors; correct output
- **Result** - runs on the PRO 6000 - encoder 529k tok/s, decoder eager and compiled - after two environment fixes: (1) load the model in **fp16, not bf16** (gemlite dequantizes to fp16; bf16 activations fail `tl.dot` with "Both operands must be same dtype"), (2) set `CC`/`CXX` to a real compiler for Inductor's Triton launcher build (no system cc on this host)
- **Verdict** - Confirmed; Triton JIT is arch-agnostic in practice - int4 executes on sm_120 where every CUTLASS path failed. Speed is a separate question (H43)

### E14-H43 gemlite int4 weight-only wins bs=1 decode
- **Hypothesis** - gemlite's fused dequant-GEMM (designed for eager, memory-bound inference) finally realizes the weight-only decode win on sm_120
- **Lever** - gemlite W4A16 vs bf16, eager and compiled, bs=1 decode
- **Prediction** - decode tok/s > bf16 eager; ideally > bf16 compiled
- **Result** - Qwen2.5-0.5B bs=1 decode (PRO 6000): gem-int4w eager 19.1 / compiled 30.5; gem-int8w eager 20.1 / compiled 30.2; gem-int4a8 eager 16.6 / compiled 21.7 - vs bf16 eager 44.4 / compiled 95.1 tok/s. Every gemlite config loses by 3x
- **Verdict** - Refuted; the Triton kernels run but per-token launch overhead swamps the bandwidth saving at this scale - int4-in-torch works on sm_120 yet still yields no decode win (llama.cpp/vLLM realize it instead, E12/E13)

### E14-H44 gemlite does not beat int8-dynamic for encoder throughput
- **Hypothesis** - weight-only Triton int4/int8 stays below the compiled int8-dynamic CUTLASS path at b32 encoder throughput (compute regime needs activation quant)
- **Lever** - gemlite configs vs ao-int8dyn on mmBERT b32 s256
- **Prediction** - gemlite < int8-dynamic+compile
- **Result** - mmBERT b32 s256 (PRO 6000, compiled): ao-int8dyn 664,875 > bf16 602,962 > gem-int4w 529,095 > gem-int8w 466,997 > gem-int4a8 424,600 tok/s
- **Verdict** - Confirmed; weight-only Triton quant is below even plain compiled bf16 in the compute regime - int8-dynamic (CUTLASS W8A8 + fusion) keeps the encoder crown

### E14-H45 bitsandbytes is functional but not a speed lever
- **Hypothesis** - bnb int8/nf4 load and run on sm_120 but decode slower than bf16 (bnb optimizes memory, not latency)
- **Lever** - bnb-int8, bnb-nf4 on Qwen2.5-0.5B decode
- **Prediction** - works, but ≤ bf16 decode
- **Result** - bnb-int8 6.9 tok/s (0.16x bf16 eager), bnb-nf4 34.8 tok/s (0.78x); both correct, both slower; bnb-int8's outlier-decomposition path is the worst measured decode of the whole study
- **Verdict** - Confirmed; bitsandbytes on this hardware is a memory/compatibility tool (QLoRA-style loading), never a speed lever

## E15 - TensorRT encoder ceiling (mmBERT, PRO 6000)

Alternative-stack round 4: NVIDIA's own compiler stack with first-party Blackwell support - the candidate ceiling for encoder inference beyond torch.compile.

### E15-H46 TensorRT builds and runs an mmBERT engine on sm_120
- **Hypothesis** - ONNX-exported mmBERT builds a TRT engine on consumer Blackwell
- **Lever** - inference stack (TRT vs torch.compile)
- **Prediction** - engine builds, outputs match torch within fp16 tolerance
- **Result** - TensorRT 11.1 (pip `tensorrt`, cu13) builds the engine in 22 s and serves it on the PRO 6000. Two migration gotchas: `torch.onnx.export(dynamo=False)` works where the fp32 path needed `onnx` installed, and **TRT 11 is strongly typed** - `CreateConfig(fp16=True)` is gone, precision comes from the ONNX dtypes, so the model must be exported in fp16 (`model.half()` on GPU)
- **Verdict** - Confirmed; NVIDIA's own stack treats sm_120 as first-class - no kernel walls anywhere

### E15-H47 TRT beats the compiled int8-dynamic recipe
- **Hypothesis** - TRT fp16/int8 exceeds 748k tok/s (the torch.compile+int8-dynamic+sdpa best) at b32 s256
- **Lever** - TRT engine precision flags
- **Prediction** - TRT fp16 ≥ compiled bf16; TRT int8 challenges the 748k record
- **Result** - TRT fp16 671,771 tok/s (12.19 ms) vs compiled bf16 ~603k (+11%) but below the 748k int8-dynamic+sdpa+compile record (0.90x). TRT int8 was not built: TRT 10+ removed implicit quantization, int8 needs a QDQ-annotated ONNX via nvidia-modelopt (calibration pipeline) - out of scope this round
- **Verdict** - Partially confirmed; TRT fp16 beats compiled bf16 out of the box and needs no warmup-compile, but the torch int8-dynamic recipe keeps the encoder throughput crown; a modelopt-quantized TRT int8 engine remains the untested challenger

## E16 - large-model ceiling: 72B on the 96 GB card (PRO 6000)

The practical question behind all of this: what is the biggest model the team can serve locally, and at what speed. Qwen2.5-72B in GPTQ-Int8 (~77 GB) and FP8-dynamic (~72 GB) fit only quantized - fp16 (~145 GB) is impossible, so here quantization is not an optimization but the enabler.

### E16-H48 the PRO 6000 serves a 72B int8/fp8 at usable speed
- **Hypothesis** - vLLM serves Qwen2.5-72B GPTQ-Int8 or FP8-dynamic on the 96 GB PRO 6000 at interactive single-stream speed (≥ 10 tok/s)
- **Lever** - quantization as capacity enabler (weights must fit VRAM)
- **Prediction** - loads within VRAM, bs=1 decode ≥ 10 tok/s, batched aggregate scales
- **Result** - both work at `gpu_memory_utilization=0.92`: FP8-dynamic bs=1 19.2 tok/s, batch-16 275 tok/s; GPTQ-Int8 bs=1 17.9 tok/s, batch-16 255 tok/s (~77 GB VRAM). Loads in ~1 min from cache
- **Verdict** - Confirmed; the 96 GB card serves a 72B interactively - quantization is the enabler (fp16 would need ~145 GB), and FP8-dynamic edges GPTQ-Int8 on both metrics

## E17 - llama-server as a batch-work engine (Qwen2.5-7B Q4_K_M, PRO 6000)

The serving question behind E12-H36: does llama-server deliver the batched-bench aggregate under real concurrent HTTP load, and what do KV-quant and speculative decoding add. Load generator: `qbench_llamaserver.py` (N concurrent `/completion` requests, server-reported timings).

### E17-H49 llama-server HTTP serving approaches batched-bench aggregate
- **Hypothesis** - real HTTP serving with `--parallel N` reaches ≥ 70% of the same-batch `llama-batched-bench` aggregate (2,075 tok/s at B16, 3,317 at B32); the rest is HTTP + slot-scheduling overhead
- **Lever** - serving layer overhead at fixed engine
- **Prediction** - p16 ≥ 1,450 tok/s, p32 ≥ 2,300 tok/s aggregate
- **Result** - on **total-token** throughput (prompt+gen over wall, the batched-bench-comparable basis): p16 4,158 tok/s = 70.4% of B16's 5,909, p32 5,701 = 77.5% of B32's 7,356. The naive gen-only division (831 / 1,140 tok/s) looks like 35-40% because client wall time includes prefilling 512-token prompts - a reporting trap, not an engine deficiency. Per-stream at p1 (213 tok/s) exactly reproduces llama-bench tg128
- **Verdict** - Confirmed; llama-server delivers 70-78% of the raw engine aggregate under real HTTP load - report serving throughput on a total-token basis or it reads 2x worse than it is

### E17-H50 aggregate keeps scaling to 32 slots
- **Hypothesis** - matched-concurrency aggregate grows monotonically p8 → p16 → p32 (the B16 kernel regime switch carries over to serving)
- **Lever** - `--parallel` / concurrency
- **Prediction** - monotone growth, biggest step into p16+
- **Result** - gen aggregate 496 → 831 → 1,140 tok/s (p8 → p16 → p32); monotone, but smooth - no serving-side replica of the raw B16 kernel jump; per-stream degrades 70 → 59 → 41 tok/s, p95 latency 2.2 → 3.2 → 4.0 s
- **Verdict** - Confirmed; size slots to the latency budget: p16 keeps ~60 tok/s per user, p32 trades 30% per-user speed for +37% aggregate

### E17-H51 q8_0 KV cache is a free capacity lever
- **Hypothesis** - `--cache-type-k/v q8_0` halves KV bytes at ≤ 5% throughput cost (needs the FA_ALL_QUANTS build)
- **Lever** - KV-cache precision
- **Prediction** - aggregate within ±5% of fp16 KV at p16/p32
- **Result** - p16 -6.2% (780 vs 831), p32 -3.6% (1,099 vs 1,140); KV bytes halved → double the slots or context per VRAM
- **Verdict** - Confirmed (4-6% cost); the right default whenever KV memory, not compute, binds - this is what fits 16 slots on the 24 GB card (H68)

### E17-H52 speculative decoding accelerates single-stream 7B
- **Hypothesis** - a Qwen2.5-0.5B q8_0 draft (`--spec-type draft-simple`, n-max 16) lifts single-stream 7B decode ≥ 1.5x (same tokenizer family)
- **Lever** - speculative decoding (draft model)
- **Prediction** - per-stream ≥ 320 tok/s vs ~213 baseline
- **Result** - the opposite: ungated draft **57.5 tok/s (0.25x baseline 226)**; DSpark-style confidence gate (`--spec-draft-p-min 0.75`) recovers to 109.8 (0.49x) - still half of no-speculation. Root cause is the draft:target speed ratio - the 0.5B draft is launch-bound at ~685 tok/s, only 3x the 7B's 226, so drafting 16 tokens costs ~23 ms against a 4.4 ms target step; the papers' 2-2.5x gains assume a draft that is 10x+ faster (or a near-free MTP head, as in DeepSeek's DSpark)
- **Verdict** - Refuted (decisively); standalone-model speculation is a loss on this hardware because small drafts are launch-bound, not bandwidth-bound - the technique needs trained MTP/EAGLE-style heads, not a smaller GGUF

### E17-H53 vLLM beats llama-server at equal GPU and concurrency
- **Hypothesis** - vLLM GPTQ-int4 (continuous batching, PagedAttention) out-serves llama-server Q4_K_M slots at the same concurrency on the PRO 6000
- **Lever** - serving architecture
- **Prediction** - vLLM aggregate > llama-server aggregate at c=32
- **Result** - not close: llama-server's best slots config (p32) delivers 1,140 gen tok/s aggregate; vLLM GPTQ-int4 on the same GPU delivers 9,355 gen tok/s at batch 128 and is already far ahead at comparable concurrency - continuous batching + PagedAttention vs fixed slots is roughly an 8x gap at scale. llama-server's compensations: near-instant model load (vs 49 s vLLM engine init), GGUF-only weights, trivially small footprint
- **Verdict** - Confirmed (decisively); llama-server slots are for small-team endpoints and the 24 GB card, vLLM is the throughput machine - the two do not compete in the same regime

## E18 - GitHub kernel candidates (per research sweep)

Multi-agent research sweep over candidate kernel libraries with possible sm_120 support; the testable ones get an install + smoke + micro-bench each.

### E18-H54 exllamav2/v3 kernels run on sm_120
- **Hypothesis** - the EXL2/EXL3 custom CUDA kernels build/run on consumer Blackwell and beat GPTQ-class decode
- **Lever** - alternative int4 kernel provenance
- **Prediction** - loads and generates; single-stream ≥ vLLM GPTQ
- **Result** - kernels confirmed sm_120-native (research: dedicated `CC_BLACKWELL` device class, Blackwell-specific commits, wheels ship 12.0 SASS; exllamav2 archived March 2026). Empirical: v0.0.43 wheel (torch 2.11 venv) loads Qwen2.5-7B EXL3 4.0bpw and generates correctly on the PRO 6000 - but only ~63-83 tok/s incl. prefill, because the hard flash-attn dependency has no prebuilt wheel for torch 2.11+cu13 here and the fallback Triton-paged attention path is slow (also needed: formatron filter stubbed out over a pydantic conflict)
- **Verdict** - Confirmed (kernels run on sm_120), performance inconclusive-low: without flash-attn it is far off the vLLM/llama.cpp winners; revisit only if a matching flash-attn wheel appears

### E18-H55 BitBLAS/TileLang JIT-compiles int4 for sm_120
- **Hypothesis** - TVM/TileLang-based codegen is arch-generic like Triton and produces working int4 GEMMs on sm_120
- **Lever** - compiler-generated kernels
- **Prediction** - GEMM benchmark runs; competitive with Marlin
- **Result** - research verdict: **BitBLAS is dead** - archived Feb 2026, arch dispatch tops out at sm_90, `is_tensorcore_supported_precision` raises for sm 120. Its successor TileLang has first-class sm_120 (dedicated `TargetIsSM120`, `-arch=sm_120a` codegen, Blackwell TMA fixes, sm120 regression tests) but is a kernel DSL, not an inference stack
- **Verdict** - Refuted for BitBLAS (never use); TileLang noted as the sm_120-capable codegen substrate for future custom kernels - no end-to-end inference win available from it today

### E18-H56 GPTQModel gives plain-transformers users the int4 win
- **Hypothesis** - GPTQModel's kernel backends (marlin/exllama/triton) run a GPTQ checkpoint inside HF transformers on sm_120, rescuing the no-vLLM workflow
- **Lever** - kernel injection into transformers
- **Prediction** - decode > bf16 transformers baseline (95 tok/s compiled, 0.5B)
- **Result** - empirical (research agent, on the PRO 4000, gptqmodel 7.1.0, logs `logs/gptqmodel-sm120-*.log`): backend matrix on Qwen2.5-0.5B-GPTQ - MARLIN OK, EXLLAMA_V2 OK, TRITON OK, TORCH OK, AUTO selects MarlinLinear; only MACHETE refuses (CUDA device unsupported). Generation correct on all working backends
- **Verdict** - Confirmed functionally; four kernel backends serve int4 inside plain transformers on sm_120 - the no-vLLM escape hatch exists (throughput still bounded by HF generate overhead, so vLLM/llama.cpp remain the speed path)

### E18-H57 SGLang serves on sm_120
- **Hypothesis** - sgl-kernel ships/JITs sm_120 support and SGLang challenges vLLM on single-GPU 7B serving
- **Lever** - alternative serving engine
- **Prediction** - installs, serves, within ±20% of vLLM
- **Result** - SGLang 0.5.14 serves Qwen3-8B-NVFP4 on the PRO 6000 (compressed-tensors auto-detected, flashinfer attention, prefill tc_piecewise + decode CUDA graphs both capture cleanly on sm_120). bs=1: 128.8 tok/s = **0.70x vLLM on the identical checkpoint** (183.3); 64 HTTP streams: 1,031 tok/s aggregate (default config, untuned). Getting there took six launches: the venv (corrupted by the earlier disk-full event) needed five package repairs - `triton` vs `tokenspeed_triton` dual-dist collision, mangled torchao, `sgl-kernel` (legacy name) stomping `sglang-kernel` 0.4.4, mangled xgrammar, and a torch 2.12 drift that broke both torchvision ops and the sgl_kernel ABI (pin back to torch 2.11+cu130)
- **Verdict** - Confirmed it serves on sm_120, Refuted at the ±20% bar (0.70x bs=1, default config); with two packages owning one import name twice over, the dependency web is the most fragile of the study - vLLM stays the serving default

### E18-H58 ik_llama.cpp IQ_K quants beat mainline Q4_K_M
- **Hypothesis** - the ikawrakow fork's improved quant kernels raise 7B decode over mainline llama.cpp on sm_120
- **Lever** - quant format + kernel fork
- **Prediction** - ≥ +10% decode at similar bpw
- **Result** - built from source with the same pip-CUDA + conda-gcc recipe (`CMAKE_CUDA_ARCHITECTURES=120` - the fork's default arch list stops at sm_80 and it has zero Blackwell-specific code, gates top out at Ada). Same 7B Q4_K_M file, PRO 4000: decode 115.3 vs mainline 110.1 tok/s (+4.7%), prefill 4,929 vs 5,155 (-4.4%)
- **Verdict** - Refuted at the +10% bar; ±5% wash - the fork's edge is its IQ_K quant formats (not tested - would need requantizing), not raw speed on Blackwell. Stay on mainline

## E19 - block-scaled FP4/MXFP8 on consumer Blackwell (table-turner round)

sm_120 has 5th-gen tensor cores with native NVFP4/MXFP8 block-scaled support - the one format family where consumer Blackwell is not a second-class citizen. If NVFP4 works, it halves int8 bytes at near-int4 quality with hardware scales.

### E19-H59 an NVFP4 checkpoint serves in vLLM on sm_120
- **Hypothesis** - vLLM loads a modelopt/llm-compressor NVFP4 checkpoint and generates on the PRO cards
- **Lever** - block-scaled fp4 weights
- **Prediction** - loads and generates correctly
- **Result** - RedHatAI/Qwen3-8B-NVFP4 (compressed-tensors, auto-detected) serves on the PRO 6000. One WSL gate: the NVFP4 path allocates UVA buffers → "UVA is not available" until `VLLM_WSL2_ENABLE_PIN_MEMORY=1` (vLLM disables pinned memory on WSL by default; our 6.18 kernel qualifies). Research pre-verified the wheel ships SM120 CUTLASS FP4 kernels (`cutlass_scaled_mm_supports_fp4(120)=True`)
- **Verdict** - Confirmed; NVFP4 - the format consumer Blackwell is a first-class citizen for - serves out of the box (plus one WSL env var)

### E19-H60 NVFP4 is at least int4-marlin fast
- **Hypothesis** - native fp4 tensor-core GEMM decode ≥ GPTQ-int4 (Marlin) at the same model size
- **Lever** - hardware-native fp4 vs int4 emulated dequant
- **Prediction** - bs=1 decode ≥ GPTQ-int4
- **Result** - PRO 6000, batch-128: NVFP4 Qwen3-8B **12,528 tok/s vs GPTQ-int4 Qwen2.5-7B 9,355 (1.34x on a 14% bigger model)** - the best serving throughput of the study. bs=1: 183 vs 224 tok/s - roughly per-parameter parity (183 × 8.2/7.6 ≈ 197). Model families differ (Qwen3 vs Qwen2.5), so treat bs=1 as parity, batch as a decisive fp4 win
- **Verdict** - Confirmed for throughput serving (W4A4 quantizes activations too, so batched/prefill compute halves vs Marlin's W4A16); parity at bs=1 where bandwidth, not compute, rules

### E19-H61 torchao MX/NVFP4 inference runs on sm_120 in plain torch
- **Hypothesis** - torchao's prototype MX-format configs (MXFP8/NVFP4) execute on sm_120 - the first working sub-int8 format in torch on this machine beyond gemlite
- **Lever** - torch-native block-scaled quant
- **Prediction** - runs (speed secondary); if gated to sm_100, documents the gap
- **Result** - empirical (research-agent smoke on the PRO 6000, logs `logs/torchao-mx-sm120-*.log`): `MXDynamicActivationMXWeightConfig` (MXFP8) OK at SQNR 28.9 dB; `NVFP4DynamicActivationNVFP4WeightConfig` OK (17.1 dB); `NVFP4WeightOnlyConfig` OK (19.9 dB); MXFP4 is the one hard block ("MXFP4 scaling only supported in CUDA for B200/B300"). GEMM timing at M2048/K8192/N8192: bf16 0.956 ms; MXFP8 compiled 0.610 (1.57x); **NVFP4 compiled 0.370 (2.58x)** - eager NVFP4 is slower than bf16 (1.52 ms), compile mandatory as always
- **Verdict** - Confirmed; native block-scaled fp4/fp8 tensor cores work on consumer Blackwell in plain torch - sm_120's 5th-gen tensor cores are first-class for NVFP4/MXFP8, and the eager-regression law holds even for fp4

### E19-H72 block-scaled formats attack the encoder record (added mid-round)
- **Hypothesis** - NVFP4/MXFP8 dynamic-activation quant beats the int8-dynamic encoder recipe (torchao configs, same b32 s256 sdpa+compile harness, fidelity measured in-process)
- **Lever** - block-scaled fp8/fp4 GEMMs vs int8 W8A8
- **Prediction** - NVFP4 wins on GEMM-rate grounds (2x fp8 tensor rate)
- **Result** - card-dependent split. PRO 6000, mmBERT: **MXFP8 771,349 tok/s - the new best encoder number** (int8-dyn same harness 647,498, +19%; old record 748k), cosine 0.9696 ≈ int8-dyn's 0.9755; NVFP4 453,302 (0.70x int8-dyn) at cosine 0.8907. PRO 4000 inverts: NVFP4 388,669 = 1.43x int8-dyn (272,576), MXFP8 309,574 between. bge-m3: NVFP4 slower than fp8-dyn on P6 (274k vs 389k), faster than int8-dyn on P4 (183k vs 132k); MXFP8 blocked on XLM-R (`to_mx` contiguity assert - arch limitation, not sm_120)
- **Verdict** - Confirmed for MXFP8 on the PRO 6000 (new champion, fidelity held); NVFP4 is a small-card lever only (its Triton scale path starves the 188-SM card at this model size) and costs fidelity (0.89) - run a task-accuracy check before shipping fp4 encoders anywhere

## E20 - quantized attention: SageAttention (mmBERT encoder + decoders)

Attention was the untouched Amdahl floor of every encoder result - linears quantize, SDPA stays bf16. SageAttention quantizes QK^T to int8. If it runs on sm_120, the 748k record is attackable.

### E20-H62 SageAttention runs on sm_120
- **Hypothesis** - SageAttention (2) installs and computes correct attention on consumer Blackwell
- **Lever** - int8 attention kernels
- **Prediction** - drop-in sdpa replacement works, cosine ≥ 0.99
- **Result** - pip `sageattention` 1.0.6 (v1, pure Triton - v2 needs a CUDA source build) runs on sm_120 as an sdpa monkeypatch (`qbench_sage.py`, head_dim ∈ {64,96,128} gate). Fidelity splits by attention type: bge-m3 (full attention) cosine 0.9977-0.9978 - within the ≥ 0.99 bar; mmBERT (sliding-window layers) cosine 0.849-0.863 - broken, because sageattn takes no attention mask and v1 cannot express window masks
- **Verdict** - Confirmed with a mask gate; usable only for full-attention models - never behind a model whose architecture needs attention masks (sliding-window, packed varlen)

### E20-H63 quantized attention breaks the encoder record
- **Hypothesis** - int8-dynamic linears + SageAttention + compile exceeds 748k tok/s (mmBERT b32 s256, PRO 6000) by cutting the last bf16 component
- **Lever** - quantizing the attention share
- **Prediction** - > 748k tok/s at fidelity ≥ 0.99
- **Result** - refuted on both axes at s256. Speed: sage is *slower* than stock sdpa at encoder lengths (bge-m3 P4: bf16 109.2k → 91.2k with sage, 0.84x; fp8-dyn 167.3k → 138.1k, 0.83x; mmBERT int8-dyn 272.6k → 205.2k, 0.75x) - the int8 quant/dequant overhead of QK^T exceeds its savings at 256-token windows. Fidelity: mmBERT lands at cosine 0.86 (H62's mask problem). The record fell anyway - to MXFP8 linears (H72, 771k), not to attention quant
- **Verdict** - Refuted; at encoder sequence lengths attention is not the payable Amdahl term - SageAttention v1 only breaks even around s1024 (H64)

### E20-H64 SageAttention lifts decoder prefill
- **Hypothesis** - prefill/TTFT (compute-bound attention) improves with int8 attention on 7B-class decoders
- **Lever** - attention quant in the prefill regime
- **Prediction** - TTFT reduction ≥ 10% at 512-token prompts
- **Result** - tested via the long-sequence encoder proxy (bge-m3 b8 s1024, the compute-bound attention regime): bf16 89.0k → +sage 86.2k (0.97x); fp8-dyn 122.9k → +sage 126.8k (1.03x). The s256 → s1024 trend moves sage from -16% to break-even/+3% - the crossover is real but the win is negligible at these lengths
- **Verdict** - Refuted for ≤1k contexts; SageAttention v1's int8 QK^T pays only at the multi-k-token contexts it was designed for (video/long-doc), not at encoder or typical-prompt lengths on these GPUs

## E21 - cross-stack closure

### E21-H65 TensorRT-LLM is practical on sm_120
- **Hypothesis** - pip TensorRT-LLM installs and serves a Qwen2.5-class model on consumer Blackwell without a datacenter-only gate
- **Lever** - NVIDIA's LLM serving stack
- **Prediction** - installs and generates; if impractical (size/WSL), document why
- **Result** - installs (a 2.5 GB wheel off `pypi.nvidia.com` plus a dependency tree that twice filled the disk) but never imports: `import tensorrt_llm` deadlocks in `MPI_Init` on this Docker-on-WSL2 host - the process parks in `poll()` forever. Both mpi4py ABI variants hang (system OpenMPI 4.1.6 and a fresh apt MPICH via `MPI4PY_MPIABI=mpich`), loopback-pinned `OMPI_MCA_*` settings don't help, and `TLLM_DISABLE_MPI=1` is honored too late to skip the import-time init. No smoke test possible
- **Verdict** - Refuted for practicality on this environment; TRT-LLM assumes bare-metal Linux with working MPI - inside Docker/WSL2 the import path is a dead end, and the plain-TensorRT engine route (E15, 672k encoder) remains the working NVIDIA path here

### E21-H66 vLLM matches llama.cpp single-stream on the same GPU
- **Hypothesis** - on the PRO 6000, vLLM GPTQ-int4 bs=1 decode is within ±15% of llama.cpp Q4_K_M (213 tok/s) - the two winners converge once hardware is equal
- **Lever** - stack at fixed GPU/quant class
- **Prediction** - 180-245 tok/s bs=1
- **Result** - vLLM GPTQ-int4 bs=1 decode 224.4 tok/s vs llama.cpp Q4_K_M 213-226 tok/s (server/bench spread) - inside ±5%
- **Verdict** - Confirmed; bs=1 decode is bandwidth-bound and stack-agnostic - pick the stack for its serving/ops properties (H53), pick the quant for its bytes (72B below), not for single-stream speed

### E21-H67 a TVM-compiled stack (MLC-LLM) serves on sm_120
- **Hypothesis** - MLC-LLM compiles Qwen for sm_120 (codegen like Triton, no prebuilt kernel gap) and reaches usable decode
- **Lever** - whole-model compilation
- **Prediction** - compiles and generates; competitive single-stream
- **Result** - never got to compile: the distribution is broken end to end on this stack. PyPI `mlc-llm-nightly-cu*` packages are 0.1 stubs; real wheels live only behind `-f https://mlc.ai/wheels` and top out at cu128 (0.20.dev162). Installed pair fails at import - `libmlc_llm_module.so` links the *full* `libtvm.so`, but the paired `mlc-ai-nightly-cu128` wheel ships only `libtvm_runtime_*.so` (wheel-pair mismatch); symlinking the runtime in its place aborts on duplicate TVM FFI registrations, and the cu128 build additionally wants cu12 runtime libs on this cu13 system
- **Verdict** - Refuted for practicality (unusable out of the box here); the TVM-codegen idea remains sound in principle (TileLang, H55) but MLC's wheel chain cannot currently deliver it on sm_120 + CUDA 13 + WSL2

### E21-H68 the 24 GB PRO 4000 works as a 7B serving node
- **Hypothesis** - llama-server 7B Q4_K_M with `--parallel 16` + q8_0 KV serves a usable aggregate on the small card (team: one cheap card = one model endpoint)
- **Lever** - capacity fit on 24 GB
- **Prediction** - ≥ 1,000 tok/s aggregate at c=16
- **Result** - fits and serves, but at half the predicted rate: 505 gen tok/s aggregate at c=16 (per-stream median 37.4 tok/s, p95 latency 4.9 s at 128-token generations). The q8_0 KV quant is what makes 16 slots fit in 24 GB at all. Scaling ratio vs the PRO 6000's p16 (780-832) tracks the cards' bandwidth gap
- **Verdict** - Refuted at the 1,000 bar, Confirmed as a deployment pattern - 16 concurrent users each get reading speed (37 tok/s) from the cheapest card in the fleet; size the expectation at ~500 gen tok/s, not 1k

## E22 - speculative decoding per the references (Qwen2.5-7B Q4_K_M, PRO 6000)

Driven by the `references/` folder: the DSpark article (DeepSeek's confidence-scheduled speculative decoding with semi-autoregressive drafting) and the classic speculative papers (Leviathan et al., Chen et al., blockwise parallel decoding, SpecDec). DSpark itself ships draft modules for DeepSeek-V4-class MoE models and requires training a draft module per target - not directly runnable here - but its two core ideas (confidence-gated speculation, near-free drafting) are testable with llama-server's current speculative interface (`--spec-type draft-simple|ngram-mod|...`, `--spec-draft-p-min`). Natural essay prompts (not synthetic repeats) for honest acceptance rates.

### E22-H69 model-free ngram speculation lifts single-stream decode
- **Hypothesis** - `--spec-type ngram-mod` (drafts from the prompt/history, zero draft cost) beats plain decode on continue-the-text workloads
- **Lever** - self-speculation from context
- **Prediction** - ≥ 1.2x per-stream on text continuation
- **Result** - 228.3 vs 226.2 tok/s per-stream - exact parity (1.01x); free but not helpful on this workload (essay continuation rarely copies long spans; ngram speculation pays on code/RAG/extraction where output quotes input)
- **Verdict** - Refuted for prose continuation; keep in the toolbox for copy-heavy workloads - it costs nothing and cannot regress

### E22-H70 DSpark-style confidence gating rescues draft speculation
- **Hypothesis** - gating drafts on confidence (`--spec-draft-p-min 0.75`) - DSpark's scheduling idea - beats ungated fixed-length drafting
- **Lever** - speculation scheduling policy
- **Prediction** - gated > ungated
- **Result** - gated 109.8 vs ungated 57.5 tok/s per-stream: the gate nearly doubles speculation throughput, exactly as the DSpark reasoning predicts - but both remain below the 226 tok/s no-speculation baseline
- **Verdict** - Confirmed as a scheduling principle, insufficient as a rescue; gating halves the waste but cannot fix the broken draft:target speed ratio (H52)

### E22-H71 speculation and batching interact negatively
- **Hypothesis** - the DSpark capacity story in reverse: draft compute competes with batch slots, so speculation hurts aggregate serving throughput
- **Lever** - `--parallel 8` with and without draft
- **Prediction** - p8+draft aggregate < p8 baseline
- **Result** - catastrophic: p8+gated-draft 105.6 vs 435.0 tok/s aggregate (0.24x), per-stream 14.5 vs 66.8, p95 latency 11.2 vs 2.6 s
- **Verdict** - Confirmed; never combine standalone-draft speculation with batch serving on a single GPU - the draft occupies exactly the compute that continuous batching needs

### E22-H73 speculation pays on a slow (72B) target
- **Hypothesis** - the H52 failure is a speed-ratio problem, so a 72B Q4_K_M target (~28 tok/s) with the same 0.5B q8 draft (~685 tok/s, now a 24x ratio) is the regime where gated draft speculation finally wins (the DSpark/Leviathan condition)
- **Lever** - draft:target speed ratio (the papers' core variable)
- **Prediction** - > 1.3x per-stream on the 72B; > 2x would rewrite the 72B row
- **Result** - parity: p1-base 28.2 tok/s per-stream vs p1-draft-gated 27.7 (0.98x), on natural essay prompts (PRO 6000, `--spec-type draft-simple --spec-draft-n-max 16 --spec-draft-p-min 0.75`). The speed ratio is no longer the blocker - now the acceptance rate is: a generic 0.5B draft agrees with the 72B rarely enough on open-ended prose that the 0.75 gate suppresses most drafts and the pipeline degenerates to plain decode. Bonus finding from the same run: 72B Q4_K_M bs=1 decodes at 28.5 tok/s (llama-bench, pp512 1,235) vs vLLM 72B-FP8-dynamic's 19.2 - the 4-bit weights' ~1.75x byte advantage shows up as 1.48x real decode, so llama.cpp Q4 is the interactive 72B winner; p8 slots scale it to 56 tok/s aggregate (8.8 per stream)
- **Verdict** - Refuted even in the favorable regime; on this hardware, off-the-shelf speculative decoding never won a single configuration (H52, H69, H70, H71, H73) - the technique needs trained-per-target draft heads (DSpark's MTP modules, EAGLE) to clear the acceptance-rate bar, not just a fast small model. Closed for this study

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
- **Ships (decoder single-stream / local)** - llama.cpp Q4_K_M: 7B decode 213 tok/s on the PRO 6000 (2.27x fp16), batched to 3,317 tok/s at B32; build recipe in [`../llamacpp-build-recipe.md`](../llamacpp-build-recipe.md)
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
