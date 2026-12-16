---
name: benchmarks
description: "Use when comparing measured configurations that the recipes did not pick: benchmark tables of tokens per second at single stream and aggregate, saturation ladders, first-token wait, VRAM, accuracy, ECE and latency on this rig, carried from the SOTA doc's Performance section."
---

# Benchmarks

Tables carried from the SOTA doc's Performance section; the recipes distill, these compare configurations the recipes did not pick.

## Contents

- [mmBERT-150M encoder](#mmbert-150m-encoder)
- [Decoder cross-stack, Qwen2.5 0.5B, 7B and 72B](#decoder-cross-stack-qwen25-05b-7b-and-72b)
- [Qwen 4 35B-A3B FP8 on vLLM, saturation](#qwen-4-35b-a3b-fp8-on-vllm-saturation)
- [Qwen 4 35B-A3B Q4_K_M on llama.cpp, saturation](#qwen-4-35b-a3b-q4_k_m-on-llamacpp-saturation)
- [GLM-5.3-Flash](#glm-53-flash)
- [DeepSeek V4.1 Flash-1017, single stream and aggregate](#deepseek-v41-flash-1017-single-stream-and-aggregate)
- [DeepSeek V4.1 Flash-1017, maximum performance](#deepseek-v41-flash-1017-maximum-performance)
- [DeepSeek V4.1 Flash-1214](#deepseek-v41-flash-1214)
- [DeepSeek V4.1 context window](#deepseek-v41-context-window)
- [DeepSeek V4.1 working comfort](#deepseek-v41-working-comfort)
- [DeepSeek V4.1 publisher quality per build](#deepseek-v41-publisher-quality-per-build)
- [Decision models on JevBench](#decision-models-on-jevbench)
- [Hallucination fine-tuned specialists](#hallucination-fine-tuned-specialists)
- [Basal-3.0 fine-tune](#basal-30-fine-tune)
- [Basal quantization round](#basal-quantization-round)
- [Quantized specialists](#quantized-specialists)
- [Smallest working CPU build of jevstyle-sharp](#smallest-working-cpu-build-of-jevstyle-sharp)
- [Basal-3.0-mini training speed](#basal-30-mini-training-speed)

## mmBERT-150M encoder

mmBERT-150M, b32 s256, one RTX PRO 6000, tokens/s; the shipped recipe against baselines (recipes mmBERT-base Setups 1-3 and 8; hypotheses E01-H1, E01-H5, E02-H7, E05-H16, E02-H8, E06-H21, E19-H72, E02-H9).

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

## Decoder cross-stack, Qwen2.5 0.5B, 7B and 72B

Decoder cross-stack, bs=1 decode / batched aggregate, tokens/s; Qwen2.5-0.5B on the RTX PRO 4000, Qwen2.5-7B on the RTX PRO 4000 and PRO 6000, Qwen2.5-72B on the PRO 6000 (recipes Qwen2.5-0.5B, Qwen2.5-7B, Qwen2.5-72B).

| stack + method | 0.5B (PRO 4000) | 7B (PRO 4000) | 7B (PRO 6000) | 72B (PRO 6000) |
|---|---|---|---|---|
| HF bf16 + compile | 95.1 / - | - | - | does not fit |
| vLLM bf16 | 373.30 / 11,789.49 (b64) | 41.28 / 1,167.36 (b32) | - | does not fit |
| vLLM fp8 | 453.31 / 20,124.63 | 71.93 / 2,109.31 | - | 19.2 / 275 (b16, fp8-dyn ckpt) |
| vLLM GPTQ-int4 | 469.83 / 18,451.62 | 115.74 / 2,786.16 | - | 17.9 / 255 (int8 ckpt) |
| vLLM AWQ-int4 | **494.85** / 18,847.86 | - | - | - |
| llama.cpp Q4_K_M | 584.27 / - | 110.12 / - | 212.85 / 3,316.53 (B32) | - |
| llama.cpp F16 | 375.75 / - | 40.97 / - | 93.63 / 1,191.52 (B16) | does not fit |

## Qwen 4 35B-A3B FP8 on vLLM, saturation

Qwen 4 35B-A3B FP8 vLLM carrier, saturation at 512 completion tokens, one RTX PRO 6000, three rounds per level, 189 requests, 0 failed (report 30, E01-H14).

| level | aggregate tok/s mean | aggregate tok/s max | per-request tok/s mean | per-request / level 1 | source |
|---:|---:|---:|---:|---:|---|
| 1 | 261.1 | 262.0 | 261.1 | 1.000 | report 30, E01-H14 |
| 2 | 448.6 | 460.5 | 224.3 | 0.859 | report 30, E01-H14 |
| 4 | 817.5 | 832.2 | 204.5 | 0.783 | report 30, E01-H14 |
| 8 | 1,444.0 | 1,523.0 | 180.8 | 0.692 | report 30, E01-H14 |
| 16 | 2,089.5 | 2,208.7 | 131.9 | 0.505 | report 30, E01-H14 |
| 32 | 3,047.4 | 3,079.2 | 96.7 | 0.370 | report 30, E01-H14 |

## Qwen 4 35B-A3B Q4_K_M on llama.cpp, saturation

Qwen 4 35B-A3B Q4_K_M GGUF on llama.cpp b12977 with the Q8_0 MTP draft at 3 drafts, one-slot launch, saturation at 512 tokens, one RTX PRO 6000, three rounds per level, 189 requests, 0 failed (report 30, E01-H3).

| level | aggregate tok/s mean | aggregate tok/s max | per-request tok/s mean | TTFT mean s | source |
|---:|---:|---:|---:|---:|---|
| 1 | 202.9 | 209.7 | 202.9 | 0.183 | report 30, E01-H3 |
| 2 | 211.7 | 217.7 | 158.9 | 1.289 | report 30, E01-H3 |
| 4 | 214.4 | 217.1 | 111.3 | 3.699 | report 30, E01-H3 |
| 8 | 205.3 | 206.9 | 69.5 | 8.877 | report 30, E01-H3 |
| 16 | 199.3 | 204.6 | 41.7 | 19.459 | report 30, E01-H3 |
| 32 | 193.3 | 195.5 | 24.1 | 41.463 | report 30, E01-H3 |

## GLM-5.3-Flash

GLM-5.3-Flash campaign, 512 and 128 completion-token means, RTX PRO 6000 + PRO 5000 pair unless marked; quality is the fixed 60-item set (matrix C0, E01-H6).

| setup, cards | 512 tok/s mean | 128 tok/s mean | quality | source |
|---|---:|---:|---|---|
| EXL3 3.05 bpw, MTP 3, gpu_split [80, 50], pair - carrier | 81.40 (81.17 / 81.73 / 81.29) | 80.12 | 60/60 | matrix C0, E01-H6 |
| EXL3 3.05 bpw, MTP 3, tuning-block reading, pair | 79.67 (79.70 / 80.49 / 78.83) | 72.04 | 60/60 (reused from E01-H4) | E01-H6 |
| EXL3 2.05 bpw, MTP, gpu_split [54, 34], pair | 75.94 (74.85 / 76.58 / 76.40) | 65.94 | 60/60 | E01-H11 |
| EXL3 2.05 bpw, MTP, one PRO 6000 | 77.20 (77.52 / 75.93 / 78.16) | 68.21 | not run | E01-H16 |
| EXL3 3.05 bpw, dynamic draft, pair | 81.47 (82.24 / 81.04 / 81.13) | 78.27 | not re-measured | E01-H12 |
| EXL3 3.05 bpw, 2 drafts, pair | 78.12 | 74.65 | not re-measured | E01-H7 |
| EXL3 3.05 bpw, 4 drafts, pair | 74.19 | 78.18 | not re-measured | E01-H13 |
| EXL3 3.05 bpw, gpu_split [88, 44], pair | 78.74 | 74.52 | not re-measured | E01-H8 |
| EXL3 3.05 bpw, no drafter, pair | 46.63 | 50.67 | not re-measured | E01-H14 |
| Maya-L IQ3_S, Project Maya MTP, pair | 60.73 (52.91 / 65.22 / 64.07) | 68.27 | 59/60 | E01-H3 |
| Maya-L IQ3_S, Project Maya DFlash2, pair | 40.60 (35.86 / 43.86 / 42.09) | 46.12 | not run | E01-H17 |

## DeepSeek V4.1 Flash-1017, single stream and aggregate

DeepSeek V4.1 Flash-1017, single stream and aggregate, 128 / 256 / 512 completion tokens, one RTX PRO 6000 unless marked; max / mean tok/s (E31, 2026-12-03 to 2026-12-05).

| stack, cards, split | build | single stream 128 | single stream 256 | single stream 512 | aggregate at 32, 256 tokens | aggregate at 32, 512 tokens | half-rate (c, tokens) | VRAM MiB | source |
|---|---|---|---|---|---|---|---|---|---|
| llama.cpp, PRO 6000, `--n-cpu-moe 30` | UD-Q4_K_XL (MXFP4 experts) | 13.23 decode-only, 1 request | 16.2 / 13.8 | - | 54.7 / 54.1 | - | - | 79,621 | report 05, 2026-12-03 |
| llama.cpp, PRO 6000, `--n-cpu-moe 20` | 2.25 | 26.8 / 23.1; `-t 16` 30.51 / 25.53 | 27.8 / 27.3 | 27.4 / 25.3 | 109.8 / 109.0 | 83.1 / 82.6 | (4, 256), (2, 512) | 80,775 | reports 08, 09 (2026-12-03), 19 (512, 2026-12-04) |
| llama.cpp, PRO 6000, `--n-cpu-moe 15` | 2.00 | 32.1 / 27.3; `-t 16` 31.7 / 26.5 | 32.0 / 30.6 | 33.2 / 32.7 | 115.9 / 115.1 | 101.7 / 99.1 | (4, 256), (4, 512) | 90,146 | report 10, 2026-12-04 |
| llama.cpp v1.1.1 (b12977), PRO 6000, `--n-cpu-moe 20` | 2.25 | 27.40 / 23.09 | - | 28.0 / 26.8 | - | 92.2 / 91.1 | (4, 512) | 80,776 | E31-H118, 2026-12-05 |
| llama.cpp v1.1.1 (b12977), PRO 6000, `--n-cpu-moe 15` | 2.00 | 34.19 / 23.85 (cold first round 3.56) | - | 33.5 / 33.0 | - | 97.0 / 95.1 (rerun with no external loops) | (2, 512) | 90,130 | E31-H118, 2026-12-05 |
| ik_llama.cpp 4c44dea7 (build 5380), PRO 6000, experts of layers 0-14 on the CPU, 32 slots | 2.00 | 4.62 / 4.05 | - | - | - | - | - | 97,400 (110,376 requested) | E31-H119, 2026-12-05 |
| ik_llama.cpp 4c44dea7 (build 5380), PRO 6000, experts of layers 0-19 on the CPU, 32 slots | 2.25 | 4.21 / 3.67; layers 0-20 12.93 / 11.32 | - | - | - | - | - | 97,420; layers 0-20 97,428 (100,380 / 96,910 requested) | E31-H119, 2026-12-05 |
| llama.cpp, PRO 6000 + PRO 5000, `-ts 96,72 --n-cpu-moe 6 -t 16` | 2.25 | 40.87 / 35.02 | 43.2 / 41.7 | 39.3 / 35.7 | 179.1 / 159.4 | 141.4 / 140.6 | (2, 256), (4, 512) | 69,596 + 70,395 | reports 18, 19, 2026-12-04 |
| Strata 0.2.13, PRO 6000 | 2.25 | 35.9 / 29.25 | 55.3 / 50.8 | 62.3 / 54.0 | 51.5 / 45.5 | 67.7 / 66.7 | (4, 256), (4, 512) | 96,246 | reports 11, 19, 2026-12-04 |
| Strata 0.2.13, PRO 6000 | 2.00 | 73.5 / 54.0 | 67.1 / 59.6 | 61.4 / 59.2 | 68.6 / 64.0 | 70.7 / 70.4 | (2, 256), (4, 512) | 96,242 | report 20, 2026-12-04 |
| NInfer 2026-12-03.2 (5e19e3d5), PRO 6000, `--expert-residency host --expert-host-mib 109260`, 32 lanes, no drafter | WaveCut IQ1_M (IQ4_NL Engram) | 31.62 / 25.92 (cold first round 16.81) | - | 32.5 / 31.4 | - | 297.1 / 280.9 | (8, 512) | 71,634 | E31-H120, report 23, 2026-12-05 |
| NInfer + embedded DSpark drafter, PRO 6000, `--spec dspark --draft-tokens 3`, 8 lanes | WaveCut IQ1_M (IQ4_NL Engram) | 63.07 / 49.38 | - | 51.6 / 50.8 | - | 175.0 / 171.0 (24 of 189 requests failed, all at level 32, HTTP 429) | (1, 512) | 58,972 | E31-H120, report 23, 2026-12-05 |
| llama.cpp + DSpark drafter on the same card, `--n-cpu-moe 20` | 2.25 | 28.4 / 24.3 | 29.6 / 29.3 | 29.6 / 28.5 (dedicated run) | 68.8 / 68.5 | - | (2, 256) | 89,452 | report 22, 2026-12-04 |
| llama.cpp + DSpark drafter on the PRO 5000, `--n-cpu-moe 15` | 2.00 | 25.8 / 21.9 | 25.8 / 25.8 | 24.3 / 24.0 (dedicated run) | 89.9 / 89.4 | - | (2, 256) | 90,834 + 9,443 | report 21, 2026-12-04 |

## DeepSeek V4.1 Flash-1017, maximum performance

DeepSeek V4.1 Flash-1017 maximum-performance results, 512 completion tokens, one RTX PRO 6000 unless marked, 2026-12-06; every value is from report 25 and is recorded with its recipe setup (workflow deepseek-v41-maxperf).

| stack, cards | build | single stream 512 | per-request at 4 / 8 | mean first-token wait at 8, s | aggregate at 32 max / mean | half-rate (level, tok/s) | setup | source |
|---|---|---|---:|---|---:|---|---|---|
| Strata 0.2.13, PRO 6000 + PRO 5000 | 2.00 ISTA IQ2_XXS | 67.20 | 34.8 / 19.8 | 31.8 | 52.2 / 50.8 | (4, 34.8) | T8 S-best queue (Setup 13) | T8, report 25 |
| NInfer + DSpark 3 drafts, 8 lanes, PRO 6000 | WaveCut IQ1_M 1.75 | 85.50 (screen) | not measured | not measured | not measured | not measured | Setup 15 | T12, report 25 |
| NInfer, no drafter, 32 lanes, PRO 6000 | WaveCut IQ1_M 1.75 | 60.63 (T16 screen; level-1 sweep 51.2) | 36.2 / 26.71 | 2.0 | 284.2 / 270.7 | (8, 26.71) | Setup 16 | N-multi175, report 25 |
| NInfer + DSpark 3 drafts, 8 lanes, PRO 6000 | 2.00 Unsloth DSpark | 76.73 (screen; sweep level 1 77.5) | 32.6 / 23.9 | 2.7 | 209.3 / 202.6 | (2, 38.8) | Setup 18 | T3, report 25 |
| NInfer + DSpark 5 drafts, 8 lanes, PRO 6000 | Coder IQ2_XXS | 114.05 | 44.49 / 27.68 | 0.451 | 230.3 / 229.9 | (2, 63.3) | Setup 20 | K1, report 25 |
| NInfer, no drafter, 32 lanes, PRO 6000 | Coder IQ2_XXS | 83.77 | 45.3 / 28.80 | 0.122 | 299.4 / 291.9 | (4, 45.3) | Setup 23 | K2, report 25 |
| NInfer, no drafter, 32 lanes, PRO 6000, many-user screen, graphs off | WaveCut IQ1_M 1.75 | 22.1 | 22.5 / 19.4 | 0.9 | level 8: 167.7 / 155.1 | not measured | Setup 17 | T14, report 25 |
| NInfer, no drafter, 32 lanes, PRO 6000, many-user screen, graphs on | WaveCut IQ1_M 1.75 | 60.63 | 38.1 / 27.9 | 0.8 | level 8: 234.5 / 223.0 | not measured | Setup 17 | T16, report 25 |
| llama.cpp c1d3746, PRO 6000 + PRO 5000 | 2.00 ISTA IQ2_XXS | 62.07 | 36.3 / 27.63 | 0.28 | 164.6 / 160.5 | (4, 40.3) | Setup 24 | T15, report 25 |
| llama.cpp c1d3746 + DSpark, PRO 6000 + PRO 5000 | 2.00 ISTA IQ2_XXS | 68.05 | 13.6 / 9.02 | 0.32 | 111.0 / 110.5 | (2, 39.1) | Setup 25 | T19, report 25 |

## DeepSeek V4.1 Flash-1214

DeepSeek V4.1 Flash-1214, full WaveCut 1214 IQ2_XXS build and its local cut to the 1017 Coder expert list (192 of 384 a layer, every expert on the card), NInfer-all 2026-12-15.1, 1017 winner flags, 512 tokens, 2026-12-15 (E01-H1 to E01-H3, E02-H6 to E02-H11); 1017 rows above measured on NInfer 2026-12-03.2.

| stack, cards | single stream 512 | per-request at 4 / 8 | mean first-token wait at 8, s | aggregate at 32 max / mean | setup | hypothesis |
|---|---|---|---|---|---|---|
| NInfer-all + 1214 DSpark 5 drafts, 8 lanes, PRO 6000, host experts, CUDA graphs | 61.00 (sweep level 1 53.24) | 24.3 / 20.59 | 2.679 | 203.6 / 199.0 (24 of 96 at level 32 refused, HTTP 429) | Setup 1 | E01-H1 Refuted |
| NInfer-all + 1214 DSpark 5 drafts, 8 lanes, PRO 6000 + PRO 5000, `--tensor-parallel`, CUDA graphs off | 34.52 | not measured | not measured | not measured | Setup 2 | E01-H2 Refuted |
| NInfer-all, no drafter, 8 lanes (32 lanes refused), PRO 6000, host experts, CUDA graphs | 45.11 (sweep level 1 66.57) | 38.06 / 24.91 | 0.19 | 204.7 / 201.0 (24 of 96 at level 32 refused, HTTP 429) | Setup 3 | E01-H3 Blocked |
| NInfer-all + 1214 DSpark 5 drafts, 8 lanes, PRO 6000, cut build, every expert on the card | 117.40 | not measured | not measured | not measured | Setup 6 | E02-H6 Confirmed |
| The Setup 6 line with `--draft-confidence 0.35` | 107.22 | not measured | not measured | not measured | Setup 7 | E02-H7 Refuted |
| NInfer-all, no drafter, 32 lanes, PRO 6000, cut build, every expert on the card | 86.81 (sweep level 1 85.64) | 45.95 / 28.93 | 0.123 | 290.9 / 278.9 (0 of 96 at level 32 refused) | Setup 8 | E02-H8 Confirmed |
| NInfer-all + 1214 DSpark 3 drafts, 8 lanes, PRO 6000, host experts, CUDA graphs | 74.77 on a fresh server; 98.60 after a warm-up of 36 requests at 4 and 8 | not measured | not measured | not measured | Setup 9 | E02-H9 and E02-H10 Confirmed |
| The Setup 9 line with `--expert-dma-share 1` | 66.22 on a fresh server; 100.05 after the warm-up | not measured | not measured | not measured | Setup 10 | E02-H11 Refuted (null) |

## DeepSeek V4.1 context window

DeepSeek V4.1 context-window trials, 2026-12-06; passkey at 50 percent depth, one request per configuration (report 26).

| configuration | context | request tokens | passkey | first-token wait | decode tok/s |
|---|---:|---:|---|---:|---:|
| Strata 0.2.13.1 (engine 0.1.59), ISTA 2.00, two cards, dspark on | 262,144 | 160,062 | correct | 87.5 s | 79.8 |
| Strata 0.2.13.1 (engine 0.1.59), ISTA 2.00, one card, dspark on | 262,144 | 160,062 | correct | 70.7 s | 89.7 |
| Strata 0.2.13.1 (engine 0.1.59), ISTA 2.00, two cards, dspark on | 524,288 | 320,052 | correct | 190.3 s | 72.8 |
| NInfer 2026-12-03.2, WaveCut IQ1_M 1.75, one card, bf16 KV | 524,288 | 320,052 | correct | 166.1 s | 98.7 |

## DeepSeek V4.1 working comfort

DeepSeek V4.1 working comfort, 512 completion tokens; the ranking criterion the Star Colonel set on 2026-12-05: for one user the single-stream mean as close to 100 tok/s as possible, for many users per-request speed that holds as requests are added (mean tok/s unless marked).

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

## DeepSeek V4.1 publisher quality per build

DeepSeek V4.1 publisher quality per build, ISTA-DASLab model card read 2026-12-05, reasoning effort 50; publisher figures, not measured here (Unsloth disputes the 2.00 figures).

| variant | bpw | AIME25 | GPQA-D | LCB v6 | task average | recovery | card note |
|---|---|---|---|---|---|---|---|
| base (FP8 / FP4) | n/a | 100.00 | 90.91 | 89.71 | 93.54 | 100.0% | - |
| GSQ-RCO IQ1_M | 1.75 | 100.00 | 88.38 | 88.57 | 92.32 | 98.7% | smallest |
| GSQ-RCO IQ2_XXS | 2.00 | 100.00 | 90.91 | 89.71 | 93.54 | 100.0% | recommended; closest to the base model |
| GSQ-RCO IQ2_XS | 2.25 | 100.00 | 90.40 | 89.71 | 93.37 | 99.8% | - |

## Decision models on JevBench

Decision models, 231 JevBench public items (72 original, 48 easy, 111 hard), one decision per item; accuracy, ECE, Brier and NLL from `decision_bench evaluate`, latency and VRAM from the run checkpoints (decision campaign, 2026-12-09 to 2026-12-10).

| model, card | accuracy | ECE | Brier | NLL | p50 ms | dps at 64 | VRAM MiB | source |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| AutoTrust Decider Pro Vision 27B v1.1, PRO 6000 96 GB | 0.8615 | 0.0405 | 0.1670 | 0.2817 | 154.38 | 13.86 | 93,511 | measure/results.md |
| basal-3.0-max-FP8, PRO 5000 72 GB (24 GB fit projected) | 0.8268 | 0.0521 | 0.2287 | 0.4063 | 34.6 | 10.34 | 23,039 | basal/results.md |
| decider-35b-a3b NVFP4, PRO 6000 96 GB | 0.8182 | 0.0661 | 0.2578 | 0.4620 | 29.04 | 86.62 | 87,671 | measure/results.md |
| basal-3.0-mini-FP8, PRO 5000 72 GB | 0.8009 | 0.0740 | 0.2595 | 0.4510 | 16.9 | 20.83 | 11,923 | basal/results.md |
| decider-2b, PRO 5000 72 GB | 0.7792 | 0.0841 | 0.3589 | 2.2576 | 12.76 | 34.20 | 13,399 | measure/results.md |
| **Jev-Style 2B v4, PRO 5000 72 GB (24 GB run p50 16.5 ms)** | 0.7489 | 0.0799 | 0.2989 | 0.4989 | 12.45 | 38.27 | 8,069 | measure/results.md |

## Hallucination fine-tuned specialists

Hallucination fine-tuned specialists, 2B arms on 120,000 groundrails rows, 17,969 held-out test rows; coverage is the cal-picked threshold applied to test (decision campaign, 2026-12-10).

| arm | test accuracy | ECE raw / fitted | coverage at 1 / 5 / 10 percent | JevBench accuracy / ECE | source |
|---|---:|---:|---|---:|---|
| jevstyle-sharp | 0.8561 | 0.0443 / 0.0060 | 0.1687 / 0.6054 / 0.8521 | 0.5281 / 0.1350 | hallu-eval/results.md |
| jevstyle-smooth | 0.8536 | 0.0365 / 0.0131 | 0.1180 / 0.5912 / 0.8492 | 0.5498 / 0.1832 | hallu-eval/results.md |
| decider-sharp | 0.8540 | 0.0036 / 0.0052 | 0.1429 / 0.5829 / 0.8506 | 0.6277 / 0.0964 | hallu-eval/results.md |
| decider-smooth | 0.8433 | 0.0191 / 0.0088 | none / 0.4053 / 0.8236 | 0.3550 / 0.5439 | hallu-eval/results.md |
| jevstyle-brier-primary | 0.8560 | 0.0449 / 0.0064 | 0.1250 / 0.5956 / 0.8369 | 0.5455 / 0.1335 | hallu-eval/results.md |

## Basal-3.0 fine-tune

Basal-3.0 fine-tune, same 17,969 test rows, fitted ECE from one temperature on the 12,090 cal rows; sharp arm on seeded 16,000-row subsample (E03-H16, 2026-12-11), full-data combine on full 72,003-row pool, 64,879 rows kept, 8,110 steps, `--sort-within-step --compile` (E03-H30, 2026-12-14); max gated and base-scored, not trained.

| arm | test accuracy | ECE raw / fitted | Brier | NLL | JevBench accuracy / ECE | source |
|---|---:|---:|---:|---:|---:|---|
| basal-3.0-mini base | 0.7465 | 0.1601 / 0.0187 | 0.4046 | 0.7152 | 0.8052 / 0.0848 | basal-ft/results.md |
| basal-3.0-mini sharp | 0.8366 | 0.0743 / 0.0375 | 0.2475 | 0.4047 | 0.7792 / 0.0875 | basal-ft/results.md |
| basal-3.0-max base | 0.7638 | 0.1584 / 0.0255 | 0.3838 | 0.6807 | 0.8312 / 0.0533 | basal-ft/results.md |
| basal-3.0-mini full-data combine | 0.851244 | 0.077301 / 0.028703 | 0.229727 | 0.389162 | 0.757576 / 0.095167 | basal-full-data/score.json, compare-full.json |

## Basal quantization round

Basal quantization round, both basal-3.0 sizes, same 231 JevBench public items, all 14 builds scored 231 of 231; RTX PRO 5000 72 GB (index 2), basal-serve 3.0.3 (source `basal-quant/results.md`, 2026-12-11). Drop is bf16 accuracy minus arm's, points (items), positive means arm worse; ECE rise is arm raw ECE minus bf16's. `sim-` arms hold 4-bit-valued weights in bf16 on bf16 kernels: quality only, no memory or speed claim. Real `nvfp4` is `--mode nvfp4` (torchao W4A4), not weight-only, not counted toward E02-H14.

| build | kind | accuracy | drop points (items) | raw ECE (rise) | Brier | NLL | p50 ms | dps at 64 | VRAM MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| max-bf16 | real | 0.8312 | reference | 0.0533 (reference) | 0.2324 | 0.4198 | 61.72 | 6.62 | 26,427 |
| max-fp8 | real | 0.8268 | +0.43 (+1) | 0.0521 (-0.0011) | 0.2287 | 0.4063 | 34.74 | 10.19 | 23,039 |
| max-nvfp4 | real W4A4 | 0.8182 | +1.30 (+3) | 0.0646 (+0.0114) | 0.2389 | 0.4205 | 29.06 | 11.21 | 15,237 |
| max-sim-rtn-int4 | simulated | 0.8355 | -0.43 (-1) | 0.0462 (-0.0071) | 0.2171 | 0.3935 | not claimed | not claimed | not claimed |
| max-sim-nvfp4 | simulated | 0.8052 | +2.60 (+6) | 0.0681 (+0.0148) | 0.2444 | 0.4260 | not claimed | not claimed | not claimed |
| max-sim-nf4 | simulated | 0.8312 | +0.00 (+0) | 0.0572 (+0.0040) | 0.2271 | 0.3993 | not claimed | not claimed | not claimed |
| max-sim-gptq-int4 | simulated | 0.8139 | +1.73 (+4) | 0.0613 (+0.0081) | 0.2388 | 0.4178 | not claimed | not claimed | not claimed |
| mini-bf16 | real | 0.8052 | reference | 0.0848 (reference) | 0.2599 | 0.4556 | 26.11 | 13.85 | 14,009 |
| mini-fp8 | real | 0.8009 | +0.43 (+1) | 0.0740 (-0.0108) | 0.2595 | 0.4510 | 18.22 | 20.64 | 11,923 |
| mini-nvfp4 | real W4A4 | 0.7922 | +1.30 (+3) | 0.0847 (-0.0001) | 0.2709 | 0.4685 | 20.53 | 20.76 | 10,791 |
| mini-sim-rtn-int4 | simulated | 0.4675 | +33.77 (+78) | 0.1298 (+0.0450) | 0.6651 | 1.2572 | not claimed | not claimed | not claimed |
| mini-sim-nvfp4 | simulated | 0.7965 | +0.87 (+2) | 0.0754 (-0.0094) | 0.2776 | 0.4801 | not claimed | not claimed | not claimed |
| mini-sim-nf4 | simulated | 0.7835 | +2.16 (+5) | 0.0766 (-0.0082) | 0.2673 | 0.4602 | not claimed | not claimed | not claimed |
| mini-sim-gptq-int4 | simulated | 0.7965 | +0.87 (+2) | 0.0587 (-0.0261) | 0.2622 | 0.4533 | not claimed | not claimed | not claimed |

## Quantized specialists

Quantized specialists, 17,969 held-out test rows, drop in accuracy points against bf16; decider arms on the PRO 6000, jevstyle arms on the PRO 5000; decider-gptq and jevstyle-torchao-int8w8a8 ran with CUDA graphs off, so their p50 is not comparable (source `quant/results.md`, E02-H9 to E02-H12, 2026-12-10).

| arm | bits | accuracy | ECE raw / fitted | p50 ms | drop vs bf16 |
|---|---:|---:|---:|---:|---:|
| decider-fp8-native | 8 | 0.8528 | 0.0043 / 0.0061 | 18.90 | 0.1169 |
| decider-fp8-vllm | 8 | 0.8540 | 0.0037 / 0.0063 | 32.28 | 0.0000 |
| decider-torchao-int8w8a16 | 8 | 0.8538 | 0.0041 / 0.0059 | 23.58 | 0.0167 |
| decider-torchao-mxfp8 | 8 | 0.8535 | 0.0044 / 0.0057 | 27.99 | 0.0445 |
| jevstyle-torchao-int8w8a8 | 8 | 0.8551 | 0.0437 / 0.0052 | 787.87 | 0.0946 |
| decider-torchao-nvfp4 | 4 | 0.8489 | 0.0155 / 0.0147 | 76.82 | 0.5120 |
| decider-gptq | 4 | 0.8490 | 0.0172 / 0.0077 | 153.69 | 0.4953 |
| decider-nf4 | 4 | 0.8324 | 0.0323 / 0.0220 | 19.41 | 2.1537 |
| decider-awq | 4 | 0.8239 | 0.0407 / 0.0213 | 36.67 | 3.0052 |
| jevstyle-nf4 | 4 | 0.8535 | 0.0447 / 0.0057 | 22.27 | 0.2560 |
| jevstyle-torchao-nvfp4 | 4 | 0.8526 | 0.0456 / 0.0023 | 96.60 | 0.3450 |

## Smallest working CPU build of jevstyle-sharp

Smallest working CPU build of jevstyle-sharp, E06, 2026-12-14 to 2026-12-15: weight arms are GPU simulations (torchao 0.18.0 fake quantization of the 186 decoder linears, int8 dynamic per-token activations, float32), 17,969 test rows, 0 failures; CPU rows are served builds on the Threadripper PRO 7975WX at 32 threads, single stream, p50/p90 over the 2,000-row latency sample, busy host; floors accuracy >= 0.836085 and raw ECE <= 0.064329, p50 bar 638.68 ms (sources `qat-cpu/score.json`, `qat-cpu/int1p25/score.json`, `smallest-cpu/ladder.json`, `accuracy.json`, `timing.json`).

| arm | runtime | accuracy | raw ECE | p50 ms | p90 ms | verdict |
|---|---|---:|---:|---:|---:|---|
| PTQ int4 linears | GPU simulation | 0.853025 | 0.045215 | - | - | passes (E06-H31 control) |
| PTQ int4 linears, Q2_K embedding | GPU simulation | 0.851522 | 0.046087 | - | - | passes, smallest rung (E06-H36 Confirmed) |
| QAT int4 | GPU simulation | 0.848684 | 0.043504 | - | - | below PTQ int4 (E06-H31 Refuted) |
| QAT int2 / PTQ int2 | GPU simulation | 0.770215 / 0.580834 | 0.051967 / 0.045177 | - | - | below floor (E06-H32 Refuted) |
| QAT 1.25-bit / PTQ 1.25-bit | GPU simulation | 0.733764 / 0.596583 | 0.034604 / 0.020398 | - | - | below floor (E06-H35 Refuted) |
| GGUF Q4_0 linears, Q2_K embedding, 952,180,992 B | ik_llama.cpp 84f7631a, `--rtr` | 0.851188 | 0.046452 | 453.56 | 902.63 | CPU winner (E06-H37 Confirmed) |
| same GGUF, AWS Lambda arm64 3,538 MB (~2 vCPU, Neoverse V1), 3 threads, rows 1-105 | ik_llama.cpp 84f7631a, `--rtr`, container image | 105/105 top-1 vs x86 | - | 6,075.7 | 26,636.6 | recorded: 22.81x x86 time per row (median), 0 failures, 0.504 USD per 1,000 checks (derived); 10,240 MB (6 vCPU, Neoverse N1) p50 6,636.3 ms rows 1-20 (E06-H38 Confirmed) |
| QAT int4 MatMulNBits, accuracy_level 4 | ONNX Runtime 1.32.0 | not run | - | 1,375.79 | 2,726.10 | above p50 bar (E06-H33 Refuted) |
| QAT int4 MatMulNBits, accuracy_level 0 | ONNX Runtime 1.32.0 | not run | - | 1,658.59 | 3,250.94 | above p50 bar (E06-H33 Refuted) |
| PTQ int4 W4A8 | vLLM CPU | not run | - | not timed | - | int4 kernel single-threaded, 1.64 s at M=64 against bf16 0.127 s (E06-H34 Refuted) |
| bf16, recipe Setup 5 | torch CPU float32 | 0.856419 | 0.044603 | 1,277.36 | 2,542.47 | CPU control, 17,969 rows |

## Basal-3.0-mini training speed

Basal-3.0-mini training speed, E05: torch.compile plus within-step descending length sort at micro-batches of 2 measures 1.499306x examples/s on a fixed 200-step sample and 4.5574 examples/s end to end over 1,807 steps, projecting 28,472 s (7.91 h) for the 129,758-example full epoch; end-to-end accuracy 0.839167 and fitted Brier 0.230549 (recipe Setup 4).
