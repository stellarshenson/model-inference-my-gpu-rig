---
name: benchmarks
description: "Use when comparing measured configurations that the recipes did not pick: per-model benchmark tables of tokens per second at single stream and aggregate, saturation ladders, first-token wait, VRAM, accuracy, ECE and latency on this rig, carried from the SOTA doc's Performance section."
---

# Benchmarks

Tables carried from the SOTA doc's Performance section, one per model or family; the recipes distill, these compare configurations the recipes did not pick.

## Contents

- [Public benchmarks (external)](#public-benchmarks-external)
- [mmBERT-base encoder, b32 s256](#mmbert-base-encoder-b32-s256)
- [Decoder cross-stack, Qwen2.5-0.5B, 7B and 72B](#decoder-cross-stack-qwen25-05b-7b-and-72b)
- [Qwen 4 35B-A3B FP8 on vLLM, saturation](#qwen-4-35b-a3b-fp8-on-vllm-saturation)
- [Qwen 4 35B-A3B Q4_K_M on llama.cpp, saturation](#qwen-4-35b-a3b-q4_k_m-on-llamacpp-saturation)
- [Qwen 4 35B-A3B FITQ-4.0bpw on Project Maya, saturation](#qwen-4-35b-a3b-fitq-40bpw-on-project-maya-saturation)
- [Qwen 4 35B-A3B single stream and near-1M prompt](#qwen-4-35b-a3b-single-stream-and-near-1m-prompt)
- [Mistral 5 Nano, one agent](#mistral-5-nano-one-agent)
- [Mistral 5 Nano, saturation ladders](#mistral-5-nano-saturation-ladders)
- [Mistral 5 Nano, several agents near 70 tok/s](#mistral-5-nano-several-agents-near-70-toks)
- [Mistral 5 Nano, Flare against Basalt at temperature 1.0](#mistral-5-nano-flare-against-basalt-at-temperature-10)
- [Mistral 5 Nano, Basalt against vLLM at temperature 0](#mistral-5-nano-basalt-against-vllm-at-temperature-0)
- [Mistral 5 Nano, near-1M prompt](#mistral-5-nano-near-1m-prompt)
- [Mistral 5 Nano, quality](#mistral-5-nano-quality)
- [Mistral 5 Nano, coding task](#mistral-5-nano-coding-task)
- [Mistral 5 Nano, agent task and tool calls](#mistral-5-nano-agent-task-and-tool-calls)
- [Muse Glimmer 1.5 30B, one agent](#muse-glimmer-15-30b-one-agent)
- [Muse Glimmer 1.5 30B, saturation ladders](#muse-glimmer-15-30b-saturation-ladders)
- [Muse Glimmer 1.5 30B, answer length](#muse-glimmer-15-30b-answer-length)
- [Muse Glimmer 1.5 30B, near-1M prompt](#muse-glimmer-15-30b-near-1m-prompt)
- [Muse Glimmer 1.5 30B, quality](#muse-glimmer-15-30b-quality)
- [Muse Glimmer 1.5 30B, coding task](#muse-glimmer-15-30b-coding-task)
- [Muse Glimmer 1.5 30B, agent task and tool calls](#muse-glimmer-15-30b-agent-task-and-tool-calls)
- [Muse Glimmer 1.5 30B, RTX PRO 5000 and RTX PRO 4000](#muse-glimmer-15-30b-rtx-pro-5000-and-rtx-pro-4000)
- [GLM-5.3-Flash](#glm-53-flash)
- [DeepSeek V4.1 Flash-1017, single stream and aggregate](#deepseek-v41-flash-1017-single-stream-and-aggregate)
- [DeepSeek V4.1 Flash-1017, maximum performance](#deepseek-v41-flash-1017-maximum-performance)
- [DeepSeek V4.1 Flash-1214 at 1,048,576, single stream and near-1M prompt](#deepseek-v41-flash-1214-at-1048576-single-stream-and-near-1m-prompt)
- [DeepSeek V4.1 Flash-1214 on NInfer-all, saturation at 1,048,576](#deepseek-v41-flash-1214-on-ninfer-all-saturation-at-1048576)
- [DeepSeek V4.1 Flash-1214 legacy setup ladder at 32,768](#deepseek-v41-flash-1214-legacy-setup-ladder-at-32768)
- [DeepSeek V4.1 Flash-1214 on Project Maya, saturation](#deepseek-v41-flash-1214-on-project-maya-saturation)
- [DeepSeek V4.1 Flash-1017 context window](#deepseek-v41-flash-1017-context-window)
- [DeepSeek V4.1 Flash-1017 working comfort](#deepseek-v41-flash-1017-working-comfort)
- [DeepSeek V4.1 Flash-1017 publisher quality per build](#deepseek-v41-flash-1017-publisher-quality-per-build)
- [Decision models on JevBench](#decision-models-on-jevbench)
- [Hallucination fine-tuned specialists](#hallucination-fine-tuned-specialists)
- [Basal-3.0 fine-tune](#basal-30-fine-tune)
- [Quantized specialists](#quantized-specialists)
- [Smallest working CPU build of jevstyle-sharp](#smallest-working-cpu-build-of-jevstyle-sharp)
- [Basal quantization round](#basal-quantization-round)

## Public benchmarks (external)

Third-party and publisher benchmarks for the model sizes this rig runs (not the Max, Pro or Flash siblings), read 2026-12-27. External context, never measured here: full-precision public numbers from Artificial Analysis model pages (Artificial Analysis Intelligence Index v5.1.1, each at the effort named; index versions are not mixed) and from publisher model cards; this rig's quantized builds and measured speeds are in the recipes and the sections above. A dash means the source shows no score.

| Model (size this rig runs) | AA Intelligence Index v5.1.1 (effort) | Agentic and terminal work | Knowledge and reasoning | Multimodal | Non-hallucination rate | Output tok/s |
|---|---|---:|---:|---:|---:|---:|
| DeepSeek V4.1 Flash 1214 (763B MoE, 16B active) | 40 (max; 37 high) | Terminal-Bench 4.1 55.6%, TB-Science 41.4%, FrontierCode-AA 2.0 28.4%, AutomationBench-AA v1.5 75.8%, AA-Briefcase 1632 | HLE-Diamond 33.1%, MLCR-AA 32.2%, FrontierPhysics 3.1% | - | 35.82% (accuracy 38.77%) | 213 |
| Mistral 5 Nano (95.2B MoE, 6.7B active) | 34 (max) | Terminal-Bench 4.1 33.8%, TB-Science 19.0%, FrontierCode-AA 2.0 28.2%, AutomationBench-AA v1.5 75.2%, AA-Briefcase 1590 | HLE-Diamond 24.6%, CritPt v2 Hard Subset 40.0%, FrontierPhysics 2.9% | MMMU-Pro 78% | 82.37% (accuracy 19.67%) | 291 |
| Muse Glimmer 1.5 30B (29.6B dense) | 31 (xhigh) | Terminal-Bench 4.1 34.8%, TB-Science 18.1%, FrontierCode-AA 2.0 26.2%, AutomationBench-AA v1.5 54.7%, AA-Briefcase 1543 | HLE-Diamond 24.7%, CritPt v2 Hard Subset 38.5%, MLCR-AA 23.3%, FrontierPhysics 1.5% | MMMU-Pro 80% | 66.08% (accuracy 20.90%) | 110 |
| DeepSeek V4.1 Flash 1017 (763B MoE, 16B active) | 31 (max) | Terminal-Bench 4.1 32.3%, Terminal-Bench 4.0 33.8%, TB-Science 13.8%, FrontierCode-AA 2.0 28.2%, AutomationBench-AA v1.5 73.5%, AA-Briefcase 1570 | HLE 43.3%, HLE-Diamond 25.3%, AA-LCR v1.1 82.7%, SciCode 55.9%, CritPt v2 Hard Subset 25.0%, GDPval-AA v2.1 1746 | MMMU-Pro 81% | 35.93% (accuracy 39.60%) | 252 |
| GLM-5.3-Flash (321B MoE, 16.7-18B active) | 26 (max) | Terminal-Bench 4.1 32.8%, Terminal-Bench 2.1 84.3%, TB-Science 4.8%, FrontierCode-AA 2.0 17.2%, AutomationBench-AA v1.5 54.0%, AA-Briefcase 1443 | GPQA Diamond 91.2%, HLE 39.9%, HLE-Diamond 18.2%, SciCode 51.6%, GDPval-AA v2.1 1655 | - | 61.65% (accuracy 28.20%) | 60 |
| Qwen 4 35B-A3B (35B + 20B n-gram, 3B active) | 24 (xhigh) | Terminal-Bench 4.1 21.7%, TB-Science 5.2%, FrontierCode-AA 2.0 16.1%, AutomationBench-AA v1.5 49.1%, AA-Briefcase 1489 | HLE-Diamond 11.1%, CritPt v2 Hard Subset 13.5%, MLCR-AA 5.6%, FrontierPhysics 2.0% | MMMU-Pro 76% | 79.56% (accuracy 18.93%) | 94 |
| Qwen3.8-Flash-Next (125B + 51B n-gram, 6B active) | not scored on v5.1.1 (28 on v5.0.2) | Terminal-Bench 4.1 24.2%, Terminal-Bench 2.1 86.1%, TB-Science 7.1%, FrontierCode-AA 2.0 27.1%, AutomationBench-AA v1.5 54.8%, AA-Briefcase 1560 | GPQA Diamond 92.3%, HLE 38.0%, HLE-Diamond 16.3%, SciCode 50.6%, AA-LCR v1.1 79.7% | MMMU-Pro 79% | 53.23% (accuracy 23.53%) | 89 |

- **Agentic and terminal work** - DeepSeek V4.1 Flash 1214 leads Terminal-Bench 4.1 at 55.6% and Terminal-Bench-Science 0.1 at 41.4% (index 40); DeepSeek V4.1 Flash 1017 leads HLE 43.3% and AA-LCR v1.1 82.7%; GLM-5.3-Flash's vendor table claims Terminal-Bench 2.1 84.3, DeepSWE v1.1 63.4, NL2Repo 56.3 and Toolathlon Verified 78.4; Qwen3.8-Flash-Next's card claims DeepSWE 1.1 58.7, SWE-bench Pro 62.5, SWE-bench Multilingual 81.0 and LiveCodeBench v6 91.9
- **Reasoning, science and knowledge** - Qwen3.8-Flash-Next GPQA Diamond 92.3%; GLM-5.3-Flash GPQA Diamond 91.2% and HLE 39.9%; DeepSeek V4.1 Flash 1017 HLE 43.3% and SciCode 55.9%; DeepSeek V4.1 Flash 1214 HLE-Diamond 33.1% and MLCR-AA 32.2%
- **Vision and multimodal** - MMMU-Pro: DeepSeek V4.1 Flash 1017 81%, Muse Glimmer 1.5 30B 80%, Qwen3.8-Flash-Next 79%, Mistral 5 Nano 78%, Qwen 4 35B-A3B 76%; Qwen3.8-Flash-Next card: OSWorld 2.0 19.4 / 52.3, AndroidWorld 84.5, RealWorldQA 88.5, MathVision 90.6 / 95.7, LVBench 76.6
- **Low hallucination (AA-Omniscience v1.1 non-hallucination rate)** - Mistral 5 Nano 82.37%, Qwen 4 35B-A3B 79.56%, Muse Glimmer 1.5 30B 66.08%, GLM-5.3-Flash 61.65%, Qwen3.8-Flash-Next 53.23%, DeepSeek V4.1 Flash 1017 35.93% and 1214 35.82%
- **Provider output speed (hardware not named)** - Mistral 5 Nano 291 tok/s, DeepSeek V4.1 Flash 1017 252, 1214 213, Muse Glimmer 1.5 30B 110, Qwen 4 35B-A3B 94, Qwen3.8-Flash-Next 89, GLM-5.3-Flash 60
- **Small models and cards** - Muse Glimmer 1.5 30B (29.6B dense) scores 31 with MMMU-Pro 80% and Terminal-Bench 4.1 34.8%; Qwen 4 35B-A3B (3B active) scores 24 with 79.56% non-hallucination and 94 tok/s; the Qwen 4 35B-A3B card's benchmark section is an image with no numeric text; Qwen3.8-Flash-Next has no v5.1.1 index score (v5.0.2 snapshot: 28)

## mmBERT-base encoder, b32 s256

mmBERT-base (150M ModernBERT encoder), b32 s256, one RTX PRO 6000, tokens/s; the shipped recipe against baselines (recipes mmBERT-base Setups 1-3 and 8; hypotheses E01-H1, E01-H5, E02-H7, E05-H16, E02-H8, E06-H21, E19-H72, E02-H9).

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

## Decoder cross-stack, Qwen2.5-0.5B, 7B and 72B

Qwen2.5 dense decoder cross-stack, bs=1 decode / batched aggregate, tokens/s; Qwen2.5-0.5B on the RTX PRO 4000, Qwen2.5-7B on the RTX PRO 4000 and PRO 6000, Qwen2.5-72B on the PRO 6000 (recipes Qwen2.5-0.5B-Instruct, Qwen2.5-7B-Instruct, Qwen2.5-72B-Instruct).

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

Qwen 4 35B-A3B FP8 vLLM carrier (Setup 1 on vLLM `0.35.0rc1.dev648+gd27e3d87f`, booking-shim forwarder), saturation at 512 completion tokens, context 1,048,576 (the trained model maximum), one RTX PRO 6000, default serve.sh flags and empty active_extra_args, loaded on attempt 1, three rounds per level, 189 requests, 0 failed (E02-H21, E02-H25). Peak aggregate mean 3004.65 tok/s at level 32 (11.1742x the level-1 aggregate mean 268.89; peak single-round 3109.51 tok/s at level 32 round 2); half-rate threshold 134.447 tok/s, half-rate point 8 lanes (level 8 at 179.35 holds it, level 16 at 133.64 is below); first level below 90 percent of level 1 (242.004 tok/s) is level 2 (233.09), first below 50 percent is level 16 (133.64); 0 failed of 189 requests, E02-H25 Confirmed. TTFT mean is n/a on all 189 rows: `ttft_s` is empty because at measurement time `src/scripts/bench_saturation.py` counted a first token only on `delta.content` or `delta.reasoning_content` while the Rust frontend streams reasoning deltas under `delta.reasoning`; fixed after the run in wf_d1ecf796-cc4 (`delta.reasoning` and `message.reasoning` accepted, regression test added), and the recorded CSVs were not rerun; wall throughput is the recorded measure.

| level | aggregate tok/s mean | aggregate tok/s max | per-request tok/s mean | per-request tok/s median | per-request / level 1 | aggregate / level 1 | TTFT mean s | source |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 268.89 | 272.34 | 268.89 | 271.94 | 1.0000 | 1.0000 | n/a | E02-H25 |
| 2 | 466.11 | 474.07 | 233.09 | 232.95 | 0.8668 | 1.7334 | n/a | E02-H25 |
| 4 | 829.73 | 833.88 | 207.49 | 207.81 | 0.7716 | 3.0857 | n/a | E02-H25 |
| 8 | 1432.61 | 1513.11 | 179.35 | 188.07 | 0.6670 | 5.3278 | n/a | E02-H25 |
| 16 | 2131.51 | 2190.96 | 133.64 | 133.43 | 0.4970 | 7.9270 | n/a | E02-H25 |
| 32 | 3004.65 | 3109.51 | 96.04 | 95.75 | 0.3572 | 11.1742 | n/a | E02-H25 |

Legacy lower-context ladder at 32,768 context (E01-H14, 2026-12-08, vLLM `0.35.0rc1.dev528+gfce098680`), saturation at 512 completion tokens, one RTX PRO 6000, three rounds per level, 189 requests, 0 failed (report 30, E01-H14); measured before the maximum-context rule, a legacy lower-context diagnostic, not the current protocol result and not comparable like for like with the 1,048,576-context ladder above.

| level | aggregate tok/s mean | aggregate tok/s max | per-request tok/s mean | per-request / level 1 | source |
|---:|---:|---:|---:|---:|---|
| 1 | 261.1 | 262.0 | 261.1 | 1.000 | report 30, E01-H14 |
| 2 | 448.6 | 460.5 | 224.3 | 0.859 | report 30, E01-H14 |
| 4 | 817.5 | 832.2 | 204.5 | 0.783 | report 30, E01-H14 |
| 8 | 1,444.0 | 1,523.0 | 180.8 | 0.692 | report 30, E01-H14 |
| 16 | 2,089.5 | 2,208.7 | 131.9 | 0.505 | report 30, E01-H14 |
| 32 | 3,047.4 | 3,079.2 | 96.7 | 0.370 | report 30, E01-H14 |

## Qwen 4 35B-A3B Q4_K_M on llama.cpp, saturation

Qwen 4 35B-A3B Q4_K_M GGUF on llama.cpp b12977 with the Q8_0 MTP draft at 3 drafts, one-slot launch, saturation at 512 tokens at 32,768 context (legacy lower-context diagnostic at 32,768 context, measured before the maximum-context rule; not a current protocol result and not comparable like for like with the 1,048,576-context readings), one RTX PRO 6000, three rounds per level, 189 requests, 0 failed (report 30, E01-H3).

| level | aggregate tok/s mean | aggregate tok/s max | per-request tok/s mean | TTFT mean s | source |
|---:|---:|---:|---:|---:|---|
| 1 | 202.9 | 209.7 | 202.9 | 0.183 | report 30, E01-H3 |
| 2 | 211.7 | 217.7 | 158.9 | 1.289 | report 30, E01-H3 |
| 4 | 214.4 | 217.1 | 111.3 | 3.699 | report 30, E01-H3 |
| 8 | 205.3 | 206.9 | 69.5 | 8.877 | report 30, E01-H3 |
| 16 | 199.3 | 204.6 | 41.7 | 19.459 | report 30, E01-H3 |
| 32 | 193.3 | 195.5 | 24.1 | 41.463 | report 30, E01-H3 |

## Qwen 4 35B-A3B FITQ-4.0bpw on Project Maya, saturation

Qwen 4 35B-A3B FITQ-4.0bpw on Project Maya v1.2.19, saturation at 512 completion tokens, context 1,048,576 (the trained model maximum), parallel 1 (default, no `--parallel`), drafting mtp+lookup, one RTX PRO 6000, three rounds per level, 189 requests, 0 failed (E02-H20); the 32,768-context `--parallel 8` run (E02-H19, level-1 174.49 tok/s, peak aggregate mean 180.62 tok/s at level 32, half-rate 2 lanes) is a non-protocol diagnostic because `--parallel > 1` disables MTP drafting.

| level | aggregate tok/s mean | aggregate tok/s max | per-request tok/s mean | per-request / level 1 | TTFT mean s | source |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 270.91 | 287.32 | 270.90 | 1.0000 | 0.106 | E02-H20 |
| 2 | 286.65 | 288.45 | 214.46 | 0.7917 | 0.905 | E02-H20 |
| 4 | 287.35 | 287.84 | 148.90 | 0.5496 | 2.690 | E02-H20 |
| 8 | 286.53 | 286.87 | 97.38 | 0.3595 | 6.264 | E02-H20 |
| 16 | 287.36 | 287.63 | 60.58 | 0.2236 | 13.367 | E02-H20 |
| 32 | 287.71 | 288.19 | 36.32 | 0.1341 | 27.643 | E02-H20 |

## Qwen 4 35B-A3B single stream and near-1M prompt

Qwen 4 35B-A3B single stream and near-1M prompt at the same 1,048,576 context (the trained model maximum) on one RTX PRO 6000: Setup 5 Project Maya v1.2.19 FITQ-4.0bpw against Setup 1 vLLM pip nightly FP8 with MTP 3 and the booking-shim forwarder (E02-H15 to E02-H18, E02-H21 to E02-H24).

| setup | context | 512 tok/s mean (rounds) | 128 tok/s mean (rounds) | mean decode | quality | near-1M prompt | source |
|---|---:|---|---|---:|---|---|---|
| Setup 5 Project Maya v1.2.19, FITQ-4.0bpw | 1,048,576 | 282.74 (250.53 / 298.82 / 298.86) | 268.68 (264.52 / 272.56 / 268.97) | 298.10 at 512, 272.93 at 128 | 60/60 | 1,034,992 tokens answered 7391, wall 222.30 s, 4,636 tok/s prefill, 146.2 tok/s decode | E02-H16, E02-H17, E02-H18 |
| Setup 1 vLLM pip nightly FP8, MTP 3, booking-shim forwarder | 1,048,576 | 263.82 (241.16 / 275.31 / 275.00) | 257.25 (257.00 / 257.73 / 257.01) | n/a | 60/60 | 1,034,992 tokens answered 7391, wall 59.672 s, TTFT 59.566 s, 17,375.5 tok/s prefill, 246.04 tok/s decode | E02-H21 to E02-H24 |

Setup 1 at 512 is 6.69% lower (0.9331x) than Setup 5's 282.74 at the same 1,048,576 context (E02-H22 Refuted (null) against its 269.92 Confirmed bar from the legacy 32,768-context reading and 240 refutation line). Setup 1 mean decode and TTFT mean are not measured on the 512 and 128 rows: `ttft_s` is empty on all 6 rows because at measurement time `src/scripts/bench_saturation.py` counted a first token only on `delta.content` or `delta.reasoning_content` while the Rust frontend streams reasoning deltas under `delta.reasoning`; fixed after the run in wf_d1ecf796-cc4 (`delta.reasoning` and `message.reasoning` accepted, regression test added), and the recorded CSVs were not rerun; wall throughput is the recorded measure; the near-1M prompt TTFT 59.566 s came from the prompt harness and is valid.

## Mistral 5 Nano, one agent

Mistral 5 Nano (E01 to E11, 2026-12-24 to 2026-12-25) was measured on five engines at a 1,048,576-token context and effort `high`. Flare always uses temperature 1.0. The other engines ran the speed, quality and near-1M tests at temperature 0, except where a table says 1.0. The rule for several agents is a mean of at least 70 tok/s for each agent. Host load is the 1-minute load average on 64 threads; other projects used the processor during all runs. Speeds measured at different host load are not a proven ranking. No request in the speed tables failed. Every number is copied from the recipe.

One agent, 512 output tokens, one row for each engine, on the RTX PRO 6000:

| engine | server | temperature | rounds | mean tok/s | range | host load | source |
|---|---|---:|---:|---:|---:|---:|---|
| Basalt 0.11.0 - winner | 1 slot | 0 | 10 | 330.4 | 308.6 to 363.5 | 38 | E06-H24 |
| Eke Hive 42696b1 | 1 slot, `batch_rows` 32 | 0 | 35 | 261.5 | 229.2 to 316.0 | 16 to 95 | E07-H29 |
| NInfer-all 2026-12-24.5 | 1 slot | 0 | 18 | 211.7 | 196.2 to 249.1 | 24 to 37 | E01-H5 |
| Flare 0.7.11 | 1 request | 1.0 | 20 | 194.6 | 180.9 to 232.9 | 34 to 41 | E10-H40 |
| vLLM nightly `0.36.0rc1.dev801` | 12 slots, MTP 3, drafter output layer in FP8 | 0 | 30 | 105.9 | 87.9 to 118.3 | 21 to 70 | E07-H31 |

- On the RTX PRO 5000 only Basalt was measured: 1 slot, temperature 0, 282.1 tok/s (279.7 to 283.5, 3 rounds, host load 58 to 71)
- vLLM with 1 slot had 85.4 tok/s (76.9 to 90.5, 3 rounds, host load 44 to 52), less than with 12 slots

## Mistral 5 Nano, saturation ladders

Mistral 5 Nano at 1,048,576 context; test conditions in [one agent](#mistral-5-nano-one-agent).

Several agents, 512 output tokens, saturation ladders with the built-in prompt. Each cell gives total / per-agent tok/s, the mean of three rounds; the 7-slot row has two rounds:

| engine, server | card | temperature | host load | 1 agent | 2 agents | 4 agents | 8 agents | 16 agents | 32 agents | levels with at least 70 tok/s per agent |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Flare, 32 requests | PRO 6000 | 1.0 | 27 to 32 | 187.9 / 187.9 | 301.5 / 152.4 | 540.6 / 136.6 | 837.1 / 107.2 | 1,210.4 / 77.7 | 1,877.9 / 60.3 | 1, 2, 4, 8, 16 |
| Basalt, 32 slots | PRO 6000 | 0 | 26 to 37 | 302.7 / 302.7 | 289.7 / 145.4 | 492.4 / 123.2 | 736.1 / 92.2 | 1,169.5 / 73.2 | 1,289.8 / 40.4 | 1, 2, 4, 8, 16; 16 misses with the repeat rounds, 58.0 |
| vLLM, 32 slots, MTP 3 | PRO 6000 | 0 | 36 to 40 | 93.0 / 93.0 | 165.1 / 84.5 | 323.7 / 82.2 | 575.0 / 74.3 | 908.8 / 59.2 | 1,323.9 / 43.0 | 1, 2, 4, 8 |
| Eke Hive, 8 slots, `batch_rows` 8 | PRO 6000 | 0 | 169 to 186 | 202.1 / 202.1 | 307.3 / 159.8 | 428.8 / 109.8 | 677.2 / 85.5 | not possible | not possible | 1, 2, 4, 6, 8 |
| NInfer-all, 7 slots, no drafting | PRO 6000 | 0 | 24 to 31 | 159.4 / 159.4 | 185.9 / 93.0 | 262.5 / 65.7 | not possible | not possible | not possible | 1, 2, 3 |
| NInfer-all, 32 slots, shared pool, no drafting | PRO 6000 | 0 | 59 to 142 | 75.3 / 75.3 | 128.7 / 64.4 | 171.5 / 42.9 | 215.5 / 27.0 | 233.0 / 14.6 | 294.8 / 9.2 | 1 |
| Basalt, 32 slots | PRO 5000 | 0 | 56 to 84 | 238.0 / 238.0 | 259.5 / 130.1 | 322.5 / 80.7 | 463.1 / 58.1 | 824.6 / 51.7 | 972.6 / 30.5 | 1, 2, 4 |

- Eke Hive takes at most 8 agents. It was also measured at 6 agents: 540.4 / 91.6 tok/s
- NInfer-all with 7 slots had 235.1 / 78.5 tok/s at 3 agents

## Mistral 5 Nano, several agents near 70 tok/s

Mistral 5 Nano at 1,048,576 context; test conditions in [one agent](#mistral-5-nano-one-agent).

Several agents, 512 output tokens, repeats near the limit of 70 tok/s with the built-in prompt and three other prompts; the PRO 5000 row has one run of three rounds:

| engine, server | card | temperature | agents | rounds | total tok/s | per agent tok/s | rounds at 70 or more | host load | source |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Flare, 32 requests - recommended | PRO 6000 | 1.0 | 16 | 19 | 1,211.7 (1,121.0 to 1,283.0) | 78.1 | 19 of 19 | 27 to 68 | E10-H41 |
| Flare, 32 requests - highest passing total | PRO 6000 | 1.0 | 18 | 18 | 1,218.1 (936.6 to 1,303.9) | 70.1 | 11 of 18 | 27 to 68 | E10-H41 |
| Flare, 32 requests - misses | PRO 6000 | 1.0 | 19 | 16 | 1,287.8 (1,226.1 to 1,359.6) | 69.8 | 8 of 16 | 27 to 68 | E10-H41 |
| Basalt, 16 slots - second | PRO 6000 | 0 | 12 | 10 | 971.6 (894.8 to 1,079.6) | 81.1 | 10 of 10 | 29 to 43 | E06-H28 |
| Basalt, 16 slots, second measurement | PRO 6000 | 0 | 12 | 20 | 918.5 (570.4 to 1,075.4) | 76.9 | 15 of 20 | 28 to 97 | E08-H35 |
| Basalt, 16 slots, third measurement | PRO 6000 | 0 | 12 | 20 | 876.1 (763.2 to 1,007.0) | 73.2 | 14 of 20 | 48 to 109 | E11-H44 |
| Basalt, 16 slots, third measurement - misses by 0.14 | PRO 6000 | 0 | 13 | 20 | 906.1 (763.7 to 1,050.3) | 69.86 | 10 of 20 | 48 to 109 | E11-H44 |
| Basalt, 16 slots | PRO 6000 | 0 | 10 | 20 | 880.7 (614.9 to 1,015.5) | 88.2 | 18 of 20 | 28 to 97 | E08-H34 |
| Basalt, 16 slots - misses | PRO 6000 | 0 | 16 | 10 | 1,050.4 (975.0 to 1,116.5) | 65.8 | none, highest 69.9 | 29 to 37 | E06-H28 |
| Basalt, 16 slots, third measurement - misses | PRO 6000 | 0 | 14 | 20 | 938.8 (771.7 to 1,085.1) | 67.2 | 7 of 20 | 48 to 109 | E11-H44 |
| Basalt, 16 slots, third measurement - misses | PRO 6000 | 0 | 15 | 20 | 938.4 (728.0 to 1,094.3) | 62.7 | 1 of 20 | 48 to 109 | E11-H44 |
| Basalt, 16 slots, third measurement - misses | PRO 6000 | 0 | 16 | 20 | 983.4 (847.4 to 1,164.8) | 61.6 | 2 of 20 | 48 to 109 | E11-H44 |
| vLLM, 12 slots, MTP 3, drafter output layer in FP8 - third | PRO 6000 | 0 | 12 | 10 | 841.8 (781.3 to 968.5) | 74.0 | 9 of 10 | 25 to 70 | E07-H31 |
| vLLM, the same setting, second measurement | PRO 6000 | 0 | 12 | 20 | 856.6 (782.6 to 983.0) | 75.0 | 19 of 20 | 15 to 63 | E08-H35 |
| vLLM, the same setting | PRO 6000 | 0 | 10 | 30 | 729.8 (674.2 to 825.9) | 76.6 | 30 of 30 | 21 to 70 | E07-H31 |
| vLLM, the same setting with 16 slots - misses | PRO 6000 | 0 | 12 | 10 | 709.8 (499.9 to 819.4) | 62.0 | 1 of 10 | 95 to 113 | E11-H45 |
| vLLM, 16 slots, `b12x` kernel - misses | PRO 6000 | 0 | 12 | 20 | 791.3 (691.5 to 938.4) | 69.2 | 7 of 20 | 62 to 102 | E11-H45 |
| Eke Hive, 6 slots, `batch_rows` 32 | PRO 6000 | 0 | 6 | 35 | 673.7 (634.6 to 739.2) | 116.1 | all, lowest 107.5 | 16 to 95 | E07-H29 |
| NInfer-all, 2 slots, MTP 2 | PRO 6000 | 0 | 2 | 18 | 310.1 (278.6 to 345.1) | 155.4 | all, lowest 140.4 | 24 to 37 | E04-H18 |
| Basalt, 16 slots | PRO 5000 | 0 | 8 | 3 | 641.9 (571.3 to 688.5) | 80.4 | 3 of 3 | 102 to 110 | E02-H10 |

## Mistral 5 Nano, Flare against Basalt at temperature 1.0

Mistral 5 Nano at 1,048,576 context; test conditions in [one agent](#mistral-5-nano-one-agent).

Flare with 32 requests against Basalt with 16 slots, both at temperature 1.0, in alternating blocks on the RTX PRO 6000, 512 output tokens, host load 27 to 68 for Flare and 40 to 58 for Basalt (E10-H42 Confirmed). The Flare rows for 1 and 16 agents also contain the rounds of its ladder:

| agents | Flare rounds | Flare total tok/s | Flare per agent | Basalt rounds | Basalt total tok/s | Basalt per agent |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 19 | 182.2 (149.0 to 197.0) | 182.2 | 8 | 256.6 (215.8 to 286.4) | 256.6 |
| 12 | 8 | 984.2 (952.6 to 1,034.0) | 84.5 | 8 | 658.8 (586.8 to 713.6) | 57.5 |
| 14 | 0 | not measured | not measured | 8 | 717.9 (685.0 to 791.4) | 53.7 |
| 16 | 19 | 1,211.7 (1,121.0 to 1,283.0) | 78.1 | 8 | 756.1 (699.0 to 811.8) | 49.5 |

- At 12 and at 16 agents Flare had more total, and the ranges do not overlap. With one agent Basalt had more speed

## Mistral 5 Nano, Basalt against vLLM at temperature 0

Mistral 5 Nano at 1,048,576 context; test conditions in [one agent](#mistral-5-nano-one-agent).

Basalt with 16 slots against vLLM with 12 slots, both at temperature 0, in alternating blocks on the RTX PRO 6000, 512 output tokens (E08-H34 Confirmed at 10 agents, E08-H35 Refuted, null, at 12 agents). Blocks 3 and 4 had the same host load:

| block, in order | host load | 10 agents, total tok/s | per agent | rounds at 70 or more | 12 agents, total tok/s | per agent | rounds at 70 or more |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Basalt, pass 1 | 89 falling to 47 | 969.7 (873.4 to 1,015.5) | 97.1 | 5 of 5 | 1,051.9 (1,009.5 to 1,075.4) | 88.0 | 5 of 5 |
| 1. Basalt, pass 2 | 44 rising to 97 | 765.2 (614.9 to 927.9) | 76.7 | 3 of 5 | 640.8 (570.4 to 743.9) | 53.7 | 0 of 5 |
| 2. vLLM | 63 falling to 15 | 742.7 (698.3 to 809.1) | 77.4 | 10 of 10 | 865.1 (782.6 to 983.0) | 75.4 | 9 of 10 |
| 3. Basalt | 28 to 35 | 894.0 (829.7 to 995.1) | 89.6 | 10 of 10 | 990.7 (918.2 to 1,049.4) | 82.9 | 10 of 10 |
| 4. vLLM | 26 to 33 | 738.8 (684.8 to 821.7) | 77.5 | 10 of 10 | 848.1 (794.2 to 946.2) | 74.5 | 10 of 10 |

- In blocks 3 and 4 Basalt had more total. The order is proven at 10 agents and not at 12, where the ranges overlap

## Mistral 5 Nano, near-1M prompt

Mistral 5 Nano at 1,048,576 context; test conditions in [one agent](#mistral-5-nano-one-agent).

Prompt of 1,034,999 tokens, alone on the server. Every engine answered `7391` correctly. The answers are too short for a decode rate. For Eke Hive and vLLM the prefill is the prompt tokens divided by the time to the first token:

| engine, server | card | temperature | host load | first token | prefill | highest card memory |
|---|---|---:|---:|---:|---:|---:|
| Flare, 32 requests | PRO 6000 | 1.0 | 44 to 51 | 98.1 s | 10,589.6 tok/s | 96,594 MiB |
| NInfer-all, 1 slot | PRO 6000 | 0 | not stated | 143.3 s | 7,229.7 tok/s | 66,648 MiB |
| Basalt, 16 slots | PRO 6000 | 0 | 37 to 42 | 146.6 s | 7,103.5 tok/s | 62,528 MiB |
| Eke Hive, 6 slots, `batch_rows` 32 | PRO 6000 | 0 | 34 to 37 | 147.7 s | 7,009 tok/s | 65,344 MiB |
| Basalt, 1 slot | PRO 6000 | 0 | not stated | 148.1 s | 7,042 tok/s | 62,074 MiB |
| Eke Hive, 1 slot | PRO 6000 | 0 | not stated | 159.4 s | 6,493 tok/s | 65,646 MiB |
| vLLM, 12 slots, MTP 3, drafter output layer in FP8, `b12x` kernel | PRO 6000 | 0 | 34 to 50 | 265.1 s | 3,904 tok/s | 94,618 MiB |
| vLLM, 12 slots, MTP 3, drafter output layer in FP8, `flashinfer_cutlass` kernel | PRO 6000 | 0 | 85 to 121 | 267.4 s | 3,870 tok/s | 94,540 MiB |
| vLLM, 1 slot, MTP 3 | PRO 6000 | 0 | not stated | 272.5 s | 3,798 tok/s | 94,906 MiB |
| Basalt, 32 slots | PRO 5000 | 0 | 15 to 32 | 171.4 s | 6,063.2 tok/s | 62,479 MiB |
| Basalt, 16 slots | PRO 5000 | 0 | 66 to 92 | 173.6 s | 6,038.8 tok/s | 62,315 MiB |
| Basalt, 1 slot | PRO 5000 | 0 | not stated | 176.3 s | 5,897.4 tok/s | 63,949 MiB |

## Mistral 5 Nano, quality

Mistral 5 Nano at 1,048,576 context; test conditions in [one agent](#mistral-5-nano-one-agent).

Quality on the fixed 60-item set. A score of 100 % cannot show a small difference between the setups:

| engine, server | card | temperature | host load | questions at the same time | correct |
|---|---|---:|---:|---:|---:|
| Flare, 32 requests | PRO 6000 | 1.0 | 35 to 36 | 16 | 60 of 60 |
| Basalt, 32 slots | PRO 6000 | 0 | not stated | 8 | 60 of 60 |
| Basalt, 16 slots | PRO 6000 | 0 | 102 to 108 | 12 | 60 of 60 |
| Basalt, 1 slot | PRO 5000 | 0 | not stated | 1 | 60 of 60 |
| Basalt, 16 slots | PRO 5000 | 0 | 88 to 92 | 8 | 60 of 60 |
| vLLM, 12 slots, MTP 3, drafter output layer in FP8 | PRO 6000 | 0 | not stated | 8 | 60 of 60 |
| vLLM, 16 slots, MTP 3, drafter output layer in FP8, `b12x` kernel | PRO 6000 | 0 | 91 to 93 | 12 | 60 of 60 |
| vLLM, 8 slots, MTP 3 | PRO 6000 | 0 | not stated | 8 | 60 of 60 |
| Eke Hive, 6 slots, `batch_rows` 32, two servers | PRO 6000 | 0 | not stated | 6 | 60 of 60 and 60 of 60 |
| Eke Hive, 8 slots, `batch_rows` 8 | PRO 6000 | 0 | not stated | 8 | 60 of 60 |
| Eke Hive, 6 slots, forced drafting, two servers - not usable | PRO 6000 | 0 | not stated | 6 | 50 of 60 and 45 of 60 |
| NInfer-all, 2 slots, MTP 2 | PRO 6000 | 0 | not stated | 2 | 60 of 60 |
| NInfer-all, 7 slots, no drafting | PRO 6000 | 0 | not stated | 7 | 60 of 60 |

## Mistral 5 Nano, coding task

Mistral 5 Nano at 1,048,576 context; test conditions in [one agent](#mistral-5-nano-one-agent).

Coding task `src/scripts/qbench_codegen.py`, temperature 1.0 for every engine. The output limit is 32,768 tokens, and 16,384 in the last two rows. The number of runs at the same time, the answer lengths and the host load differ, so the times are not a proven ranking:

| engine, server | card | host load | runs | checks per run | decode tok/s | mean time per run |
|---|---|---:|---|---|---|---:|
| Basalt, 1 slot | PRO 6000 | 33 to 41 | 3, one after another | 5/5, 5/5, 5/5 | 361.1 / 363.3 / 365.7 | 39.8 s |
| Flare, 32 requests | PRO 6000 | 35 to 47 | 3 together | 5/5, 5/5, 5/5 | 169.3 / 169.3 / 163.9 | 97.5 s |
| Basalt, 2 slots | PRO 6000 | 36 to 47 | 2 together | 5/5, 5/5 | 154.0 / 157.7 | 102.9 s |
| NInfer-all, 2 slots, MTP 2 | PRO 6000 | 23 to 33 | 2 together, then 1 | 5/5, 5/5, 5/5 | 145.2 / 158.8 / 223.8 | 121.8 s |
| Basalt, 16 slots | PRO 6000 | 89 to 114 | 3 together | 5/5, 5/5, 5/5 | 109.9 / 108.0 / 115.2 | 130.9 s |
| Eke Hive, 8 slots, `batch_rows` 32 | PRO 6000 | 172 to 184 | 3 together | 5/5, 5/5, 5/5 | 120.7 / 139.0 / 125.0 | 142.6 s |
| Basalt, 32 slots | PRO 6000 | 53 to 81 | 3 together | 5/5, 5/5, 5/5 | 91.4 / 86.9 / 94.7 | 159.5 s |
| vLLM, 12 slots, MTP 3, drafter output layer in FP8 | PRO 6000 | 14 to 33 | 3 together | 5/5, 5/5, 5/5 | 113.3 / 109.3 / 108.5 | 185.2 s |
| vLLM, 8 slots, MTP 3 | PRO 6000 | 43 to 52 | 3 together | 5/5, 5/5, 5/5 | 99.9 / 104.0 / 101.8 | 185.9 s |
| Basalt, 1 slot | PRO 5000 | not stated | 3, one after another, one seed | 5/5, 5/5, 5/5 | 290.8 / 268.2 / 290.9 | 52.9 s |
| Eke Hive, 1 slot | PRO 6000 | 170 to 193 | 3, one after another | 0/5, 5/5, 0/5, all cut at the limit | 185.2 / 198.6 / 180.6 | no rank, answers cut |

## Mistral 5 Nano, agent task and tool calls

Mistral 5 Nano at 1,048,576 context; test conditions in [one agent](#mistral-5-nano-one-agent).

Agent task and tool calls, Basalt with 1 slot on the RTX PRO 6000, temperature 1.0:

| test | host load | passed | detail | source |
|---|---:|---:|---|---|
| Agent task `jupyterlab-hello-anim`, DeepSeek Harness 0.1.5-rc.1 | 26 to 60 | 8 of 8 runs | reward 1 and 6 of 6 checks in each run; median 162.6 s and mean 194.2 s per run (108.1 to 326.7); 245 requests; largest prompt 80,613 tokens | E09-H37 |
| Tool calls | not stated | 5 of 5 tests | one tool, round with the tool result, two tools in one reply, one tool streamed, one tool on the Anthropic route | E09-H36 |
| Claude Code 2.1.358 through the start script, one file edit | 69 to 77 | 1 of 1 session | 3 requests, largest prompt 13,462 tokens, 9.7 s for the whole command | E11-H46 |

- NInfer-all, Eke Hive, vLLM and Flare each returned one valid tool call and used its result on the OpenAI route. No other setup ran the agent task
- "Not stated" means that the recipe gives no host load for that test

## Muse Glimmer 1.5 30B, one agent

Muse Glimmer 1.5 30B (E01, 2026-12-26 to 2026-12-27) was measured on five engines at the maximum 1,048,576-token context and effort `high`. Flare clamps every request to fixed temperature 1.0; the other engines ran the speed, quality and near-1M tests at temperature 0. The rule for several agents is the brief's: the highest total tok/s at a level where each agent keeps at least half its level-1 per-request speed and at least 50 tok/s per agent. Coding runs used the publisher sampling temperature 1.0, top_p 0.95, top_k 64. Host load is the 1-minute load average on 64 threads and ranged 2.96 to 16.39 across the trials; other projects used the processor during all runs. Every accepted server start was cooled (56 C for NInfer-all, 50 C for Basalt coding, vLLM batches after batch 1 and long prompts) because GPU temperature is a measured confound on the 300 W card. No request in the speed tables failed. Every number is copied from the recipe.

One agent, 512 output tokens, mean of three rounds unless noted:

| engine, server, build | card | context | mean tok/s | range | source |
|---|---|---:|---:|---:|---|
| NInfer-all 2026-12-26.16, 1 slot, 15 drafts (tuned) - winner | PRO 6000 | 1,048,576 | 644.8 | 602.1 to 669.3 | E01-H4 |
| Basalt 0.11.0, MXFP8 8-bit pack, 1 slot, `--kv int8 --spec 16` (screen) | PRO 6000 | 1,048,576 | 402.0 | 387.3 to 410.3 | E01-H2 |
| Basalt 0.11.0, MXFP8 8-bit pack, 1 slot, tuned confirmed | PRO 6000 | 1,048,576 | 420.1 | 400.6 to 439.2 | E01-H2 |
| vLLM 0.36.0rc1.dev801, BF16 + BF16 drafter, 1 slot (screen) | PRO 6000 | 1,048,576 | 255.5 | 225.4 to 270.8 | E01-H3 |
| NInfer-all 2026-12-26.16, WaveCut NVFP4, 1 slot, 7 drafts (screen) | PRO 6000 | 1,048,576 | 418.7 | 390.4 to 433.3 | E01-H4 |
| NInfer-all 2026-12-26.16, IQ3_XXS, 1 slot, 15 drafts | PRO 6000 | 1,048,576 | 463.9 | 416.7 to 498.7 | stage 8 |
| llama.cpp b13721, BF16 GGUF, 1 slot | PRO 6000 | 1,048,576 | 202.6 | 175.7 to 218.1 | E01-H5 |
| Flare 0.7.11, EXL3 6.0 bpw, 1 request, fallback | PRO 6000 | 262,144 | 438.3 | 368.7 to 473.5 | E01-H1 |
| NInfer-all 2026-12-26.16, 1 slot, 15 drafts | PRO 5000 | 1,048,576 | 594.2 | 550.5 to 618.0 | stage 6 action 6 |
| Basalt 0.11.0, STQ-2.50bpw-Attn3.00, 1 slot, `--kv nvfp4` | PRO 4000 | 1,048,576 | 340.5 | 295.9 to 387.1 | E01-H14 |

- vLLM NVFP4's level 1 on its 32-slot multiagent ladder is 661.5 tok/s (640.6 to 700.7); the build was tested as the multiagent profile's smaller build and its one-agent launch was not measured, so the one-agent pick stays NInfer-all 644.8
- Fresh-prompt checks: NInfer-all tuned 371.32 on its own fresh prompt (-42.4 %) and 736.33 on the cooled common prompt (+14.2 %); Basalt tuned 296.97 on its own prompt (-29.3 %) and 380.86 on the common prompt (-9.3 %); the own-prompt readings are more than 10 % below the ladder mean, so ranking uses them
- RTX PRO 5000 NInfer-all: highest total 617.6 at level 2, half-rate point level 4, fresh prompt 257.9, level 1 at 128 tokens 571.9
- RTX PRO 4000 Basalt STQ: peak 389.2 at level 4, half-rate point level 4, fresh level 1 139.89, level 1 at 128 tokens 265.90, 9,727 MiB VRAM free at ready

## Muse Glimmer 1.5 30B, saturation ladders

Muse Glimmer 1.5 30B at 1,048,576 context; test conditions in [one agent](#muse-glimmer-15-30b-one-agent).

Several agents, 512 output tokens, saturation ladders with the built-in prompt. Each cell gives total / per-agent tok/s, the mean of three rounds, 0 failed of 189:

| engine, server | card | context | 1 agent | 2 agents | 4 agents | 8 agents | 16 agents | 32 agents |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| vLLM NVFP4, 32 slots, tuned - winner | PRO 6000 | 1,048,576 | 661.5 / 661.5 | 1,289.3 / 655.0 | 2,031.1 / 542.3 | 2,928.2 / 391.3 | 3,937.2 / 261.9 | 4,547.0 / 151.4 |
| vLLM BF16, 32 slots, tuned `nvfp4_swa_fp8` KV | PRO 6000 | 1,048,576 | 271.1 / 271.1 | 498.7 / 251.7 | 927.7 / 243.8 | 1,635.2 / 205.3 | 2,148.6 / 134.7 | 2,104.3 / 66.4 |
| NInfer-all NVFP4, 32 slots, drafting off | PRO 6000 | 1,048,576 | 74.4 / 74.4 | 140.4 / 70.2 | 276.3 / 69.1 | 498.0 / 62.3 | 1,007.0 / 63.1 | 1,495.8 / 46.9 |
| Basalt MXFP8, 32 slots, `--kv int8` | PRO 6000 | 1,048,576 | 401.2 / 401.2 | 480.3 / 240.2 | 387.1 / 97.3 | 420.0 / 54.4 | 513.2 / 32.1 | 649.5 / 20.3 |
| llama.cpp b13721 BF16, 32 slots | PRO 6000 | 1,048,576 | 208.1 / 208.1 | 386.2 / 193.9 | 521.5 / 133.0 | 697.6 / 89.0 | 760.5 / 48.6 | 714.4 / 23.1 |
| Flare EXL3 6.0 bpw, 32 slots, fallback, fixed 1.0 | PRO 6000 | 262,144 | 424.1 / 424.1 | 800.5 / 400.4 | 1,195.4 / 299.9 | 1,498.7 / 193.6 | 1,492.7 / 97.8 | 1,500.8 / 49.0 |
| vLLM NVFP4, 32 slots, tuned | PRO 5000 | 1,048,576 | 620.4 / 620.4 | 1,122.4 / 579.0 | 1,942.5 / 511.1 | 2,668.4 / 350.1 | 3,735.6 / 239.6 | 4,029.8 / 131.5 |

- vLLM NVFP4 PRO 6000: passing levels 1, 2, 4, 8; winner level 8, 2,928.2 total and 391.3 per agent (59.2 % of level 1), half-rate point level 8 (threshold 330.8); levels 16 and 32 have higher totals and are excluded only by the half-speed rule: 3,937.2 total / 261.9 per agent and 4,547.0 total / 151.4 per agent, both above the 50 tok/s floor; peak total 4,547.0 at level 32. RTX PRO 5000: winner level 8, 2,668.4 total and 350.1 per agent (56.4 %), levels 16 and 32 3,735.6 / 239.6 and 4,029.8 / 131.5, excluded only by the half-speed rule
- vLLM BF16 tuned control: level 8 1,635.2 total and 205.3 per agent (+102.66 tok/s over its 1,532.57 control), level 16 2,148.6 total / 134.7 per agent (misses the 135.5 threshold by 0.8), level 32 2,104.3 total / 66.4 per agent
- NInfer-all 32 slots: drafting off because a block drafter runs at most 8 requests at once; highest passing level 16, 1,007.0 total and 63.1 per agent; level 32 1,495.8 total but 46.9 per agent is below the 50 tok/s floor
- Basalt MXFP8: highest passing level 2, 480.3 total and 240.2 per agent; peak 649.5 at level 32; drafting drops from 16 running slots
- llama.cpp: highest passing level 4, 521.5 total and 133.0 per agent; highest total 760.5 at level 16 with 48.6 per agent, below the 50 tok/s floor; level 32 714.4 total and 23.1 per agent
- Flare fallback at 262,144: highest passing level 4, 1,195.4 total and 299.9 per agent; level 32 1,500.8 total with 49.0 per agent, below the 50 tok/s floor
- Fresh-prompt checks: vLLM NVFP4 level 8 1,067.8 total and 145.53 per request (still passing, 61.0 % of fresh level-1 238.6); vLLM BF16 tuned level 8 718.0 total and 89.83 per request; NInfer-all, Basalt, llama.cpp and Flare have no multiagent fresh-prompt reading beyond their screen ladders

## Muse Glimmer 1.5 30B, answer length

Muse Glimmer 1.5 30B at 1,048,576 context; test conditions in [one agent](#muse-glimmer-15-30b-one-agent).

Answer length, built-in prompt, three rounds per length, cooled before each length:

| output tokens | NInfer-all NVFP4 single-thread winner, mean tok/s | lowest | highest | vLLM NVFP4 multiagent winner, mean total tok/s | lowest | highest |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 667.7 | 516.2 | 761.0 | 2,440.2 | 2,288.6 | 2,524.6 |
| 192 | 740.5 | 607.4 | 808.2 | not measured | - | - |
| 256 | 778.7 | 668.9 | 835.7 | 3,077.0 | 2,931.8 | 3,173.5 |
| 384 | not measured | - | - | 3,521.9 | 3,466.2 | 3,570.0 |
| 512 | 606.6 | 573.9 | 627.4 | 2,954.4 | 2,759.9 | 3,057.2 |
| 768 | 383.2 | 375.4 | 387.6 | 2,117.7 | 2,015.0 | 2,284.6 |

- Single-thread winner NInfer-all NVFP4: no proven difference, fastest mean 256 tokens at 778.7, next 192 at 740.5, lead 38.2 smaller than the 166.9 spread of 256's rounds; 0 stopped early; the 512-token answer-length mean 606.6 is below the ladder 644.8
- Multiagent winner vLLM NVFP4 at level 8, `--max-num-seqs 32`: fastest 384 tokens at 3,521.9 total, next 256 at 3,077.0, lead 444.9 larger than the 103.8 spread of 384's rounds; 0 stopped early; the 512-token mean 2,954.4 is +0.9 % above the ladder level-8 mean 2,928.2
- vLLM BF16 tuned control at level 8: fastest 512 tokens at 1,731.7 total (next 384 at 1,683.1, lead 48.6 larger than the 9.9 spread), then 1,550.0 at 768, 1,579.8 at 256 and 1,195.9 at 128

## Muse Glimmer 1.5 30B, near-1M prompt

Muse Glimmer 1.5 30B at 1,048,576 context; test conditions in [one agent](#muse-glimmer-15-30b-one-agent).

Prompt of 1,034,992 tokens, alone on the server. Every setup named answered `7391` correctly; the answers are too short for a decode rate on their own, so the times are reported:

| setup | card | completion tokens | first token | wall | decode tok/s | prefill tok/s |
|---|---|---:|---:|---:|---:|---:|
| NInfer-all NVFP4, draft 15 (single-thread winner) | PRO 6000 | 643 | 1,059.439 s | 1,091.315 s | 20.14 | 971.41 (server timings) |
| NInfer-all NVFP4, draft 7 (coding winner) | PRO 6000 | 687 | 1,064.032 s | 1,091.282 s | 25.17 | 967.1 (server timings) |
| vLLM BF16 tuned (multiagent control) | PRO 6000 | 327 | 757.982 s | 763.731 s | 56.71 | 1,365.46 (prompt tokens / TTFT) |
| vLLM NVFP4 tuned (multiagent winner) | PRO 6000 | 338 | 622.265 s | 625.874 s | 93.37 | 1,663.27 |
| NInfer-all IQ3_XXS, draft 15 | PRO 6000 | 580 | 1,234.327 s | 1,263.868 s | 19.6 | 833.7 (server timings) |
| Basalt STQ-2.50bpw-Attn3.00, `--kv nvfp4` | PRO 4000 | 474 | 1,681.596 s | 1,708.335 s | 17.69 | 615.8 (server timings) |

- Context 1,048,576 loaded at the first valid attempt by vLLM, Basalt, NInfer-all and llama.cpp on both one-agent and many-agents launches; Flare loaded 262,144 only and was refused 1,048,576 at export (`ignition export: error: unrecognized arguments: --context 1048576`)
- The two NInfer-all winners share one build and differ only in the draft window; their first-token times differ by 4.6 s and prefill by 0.4 %
- Not measured: near-1M prompt on the PRO 5000, on Basalt MXFP8 and on llama.cpp

## Muse Glimmer 1.5 30B, quality

Muse Glimmer 1.5 30B at 1,048,576 context; test conditions in [one agent](#muse-glimmer-15-30b-one-agent).

Quality on the fixed 60-item set. Every measured build and the BF16 reference score 60 of 60 = 100.0 %, difference 0 against the allowed 2 of 60; the set cannot separate them:

| setup | build | card | correct | completion tokens |
|---|---|---|---:|---|
| vLLM 0.36.0rc1.dev801, BF16 reference | Meta BF16 + BF16 drafter | PRO 6000 | 60 of 60 | 280 to 1,010 |
| Basalt 0.11.0 | MXFP8 8-bit pack | PRO 6000 | 60 of 60 | 258 to 1,442 |
| NInfer-all 2026-12-26.16 | WaveCut NVFP4 | PRO 6000 | 60 of 60 | 254 to 1,160 (28,560 in total) |
| llama.cpp b13721 | Meta BF16 GGUF | PRO 6000 | 60 of 60 | 254 to 939 |
| Flare 0.7.11, fixed temperature 1.0 | EXL3 6.0 bpw + QAT NVFP4 assistant | PRO 6000 | 60 of 60 | 242 to 1,604 |
| vLLM 0.36.0rc1.dev801 | Meta NVFP4 + NVFP4 assistant | PRO 6000 | 60 of 60 | 292 to 1,011 |
| NInfer-all 2026-12-26.16 | GSQ-RCO IQ3_XXS | PRO 6000 | 60 of 60 | 279 to 1,000 |
| Basalt 0.11.0 | STQ-2.50bpw-Attn3.00, `--kv nvfp4` | PRO 4000 | 60 of 60 | 231 to 892 |

## Muse Glimmer 1.5 30B, coding task

Muse Glimmer 1.5 30B at 1,048,576 context; test conditions in [one agent](#muse-glimmer-15-30b-one-agent).

Coding task `src/scripts/qbench_codegen.py`, temperature 1.0, top_p 0.95, top_k 64, seed 1, output limit 32,768. The screen ran on 2026-12-26 and the tuning on 2026-12-27; the chat template's current date changed the sampled answers between the two days, so tuning comparisons are same-day and the screen times set engine scope only:

| setup | runs | checks per run | completion tokens | decode tok/s | e2e per run | mean e2e |
|---|---|---|---:|---|---|---:|
| NInfer-all NVFP4, 7 drafts - winner, confirmed 2026-12-27 | 3 one after another | 5/5 each | 7,707 each | 206.0 / 199.7 / 196.6 | 38.61 / 38.63 / 39.24 s | 38.83 s |
| Basalt MXFP8, `--kv fp16` - runner-up, 2026-12-27 | 3 one after another | 5/5 each | 8,310 each | 160.0 / 154.0 / 152.0 | 53.92 / 54.13 / 54.77 s | 54.28 s |
| NInfer-all NVFP4, 7 drafts, screen | 3 one after another | 5/5 each | 14,599 each | 175.5 / 174.5 / 175.0 | 84.6 / 83.7 / 83.4 s | 83.9 s |
| Basalt MXFP8, `--kv int8`, screen | 3 one after another | 5/5 each | 10,408 each | 141.2 / 140.1 / 141.0 | 76.0 / 74.4 / 73.9 s | 74.8 s |
| Flare EXL3 6.0 bpw, screen, fallback 262,144 | 3 one after another | 5/5 each | 8,786 each | 180.4 / 179.1 / 178.6 | 51.68 / 49.09 / 49.22 s | 50.0 s |
| vLLM BF16, screen | 3 one after another | 5/5 each | 9,309 / 9,041 / 9,041 | 86.8 / 73.7 / 73.8 | 109.4 / 122.9 / 122.7 s | 118.3 s |
| llama.cpp b13721 BF16, screen | 3 one after another | 5/5 each | 13,035 / 10,053 / 10,053 | 71.7 / 69.9 / 70.0 | 185.0 / 144.7 / 144.1 s | 157.9 s |
| NInfer-all IQ3_XXS, 7 drafts, 2026-12-27 | 3 one after another | 5/5 each | 9,680 each | 155.6 / 150.9 / 150.8 | 64.85 / 64.21 / 64.24 s | 64.43 s |
| vLLM NVFP4, tuned | not measured | - | - | - | - | - |

- Long-prompt wait of 64,144 tokens sent twice: NInfer-all NVFP4 draft-7 cold first token 10.42 s (prefill 6.19k tok/s) and warm 0.07 s; Basalt MXFP8 `--kv fp16 --spec 16` cold 15.90 s (4,067 tok/s) and warm 0.15 s
- NInfer-all IQ3_XXS against the NVFP4 control: 64.43 against 38.83 s (+25.61 s, +65.9 %), decode median 150.86 against 199.71 tok/s, completion 9,680 against 7,707 tokens; not kept

## Muse Glimmer 1.5 30B, agent task and tool calls

Muse Glimmer 1.5 30B at 1,048,576 context; test conditions in [one agent](#muse-glimmer-15-30b-one-agent).

Agent task and tool calls, 2026-12-27, context 262,144, effort `high`, temperature 1.0, max output 65,536 tokens per request, DeepSeek Harness 0.1.5-rc.1 (headless profile with the goal-round patch):

| test | card | passed | detail | source |
|---|---|---|---|---|
| Agent task `jupyterlab-hello-anim`, NInfer-all NVFP4 draft-7 | PRO 6000 | 8 of 8 runs | reward 1 and 6 of 6 checks each; 162.7 to 222.8 s per run; 450 requests, all HTTP 200; 133,881 generated tokens; 177.67 tok/s overall; 532 tool calls; largest prompt 87,583 tokens | E01-H13 |
| Agent task `jupyterlab-hello-anim`, vLLM BF16 reference | PRO 6000 | 8 of 8 runs | reward 1 and 6 of 6 checks each; 204.3 to 259.0 s per run; 413 requests, all HTTP 200; 110,229 generated tokens; decode median 108.18 tok/s | E01-H13 |
| Tool calls, both engines | PRO 6000 | 4 of 4 tests each | one tool, two tools in one reply, round with the tool result, streamed call on the OpenAI route; the Anthropic route was not tested | E01-H13 |

- The agent task passes 8 of 8 on both builds, above the bar 7 of 8; difference against the BF16 reference 0.00. One task repeated, so it does not separate the builds
- Settings: NInfer `--default-reasoning-effort high`, vLLM `--default-chat-template-kwargs '{"reasoning_effort":"high","preserve_thinking":false}'`; the campaign chat template (copy at `configs/muse-glimmer-chat-template.jinja`, sha256 `cf102f6fe9809416ee74122bb592ac3372c2a1c431aba21b1650a68084dea118`) strips earlier thinking and keeps the active tool loop; NInfer native `--preserve-thinking` alone does not strip. NInfer `/metrics` exposes `llamacpp:*` counters, so `qbench_agent.py` reports 0 requests and tokens for NInfer; its counts are from the relay and request logs

## Muse Glimmer 1.5 30B, RTX PRO 5000 and RTX PRO 4000

Muse Glimmer 1.5 30B at 1,048,576 context; test conditions in [one agent](#muse-glimmer-15-30b-one-agent).

Other measured setups, the RTX PRO 5000 and the RTX PRO 4000:

| result | setup | measured |
|---|---|---|
| PRO 5000 single thread | NInfer-all NVFP4, 15 drafts, 1 slot | 594.2 tok/s mean at 512 tokens (550.5 to 618.0); 35,811 MiB at ready |
| PRO 5000 several agents | vLLM NVFP4, tuned, 32 slots | level 8 2,668.4 total / 350.1 per agent; peak 4,029.8 at level 32; KV 10,615,079 tokens (10.12x); 65,749 MiB at ready |
| PRO 4000 small build (E01-H14 Confirmed) | Basalt 0.11.0, STQ-2.50bpw-Attn3.00, 13.306 GB, `--kv nvfp4`, 1 slot | 340.5 tok/s (295.9 to 387.1); highest total 389.2 at level 4; half-rate point level 4; 60/60; `7391`; 9,727 MiB VRAM free; not kept as a replacement for MXFP8 on the PRO 6000 |
| Not recommended | NInfer-all 2026-12-26.16, GSQ-RCO IQ3_XXS, 16.247 GB (3.00 bpw) | 463.9 one agent (-28.1 %); coding 64.43 s (+65.9 %); 60/60; `7391`; 33,110 MiB at ready |
| Fallback only | Flare 0.7.11, EXL3 6.0 bpw, 262,144 context | 438.3 one agent; 1,195.4 total / 299.9 per agent at level 4; 60/60; coding 50.0 s |
| Screened only | llama.cpp b13721, BF16 GGUF | 202.6 one agent; 521.5 total / 133.0 per agent at level 4; 60/60; coding 157.9 s |

- The PRO 5000 first NInfer-all start took 213,994 ms for route calibration and the second 5,637 ms; the vLLM NVFP4 PRO 5000 starts took 156,830 and 107,246 ms; the PRO 6000 vLLM NVFP4 start took 327.169 s (first-use FlashInfer JIT)
- Three NInfer-all single-thread batches were discarded (controls 5.87 %, 6.22 % and 6.42 % apart, GPU temperature rise) and the first vLLM many-agents batch 2 run (6.64 % apart); their files are not used in any verdict. Basalt `--kv nvfp4` was unstable at 512 tokens (306.32, 173.75, 187.53) and is a clear loss
- Every setup runs at the maximum context: no fallback context or memory tuning was needed for vLLM, Basalt, NInfer-all or llama.cpp; Flare is the only fallback result

Recipe: [Muse Glimmer 1.5 30B](recipes/models/muse-glimmer-15-30b.md), Setups 1 to 8.

## GLM-5.3-Flash

GLM-5.3-Flash campaign, 512 and 128 completion-token means, measured at a 32,768-token window (legacy lower-context diagnostic at 32,768 context, measured before the maximum-context rule; not a current protocol result and not comparable like for like with the 1,048,576-context readings), RTX PRO 6000 + PRO 5000 pair unless marked; quality is the fixed 60-item set (matrix C0, E01-H6).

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

DeepSeek V4.1 Flash-1017, single stream and aggregate, 128 / 256 / 512 completion tokens, one RTX PRO 6000 unless marked; max / mean tok/s (E31, 2026-12-03 to 2026-12-05). Every row here used `--max-context 32768` on 2026-12-03 to 2026-12-06, before the maximum-context rule: these readings are legacy lower-context diagnostics at 32,768 context, not current protocol results and not comparable like for like with the 1,048,576-context readings.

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

DeepSeek V4.1 Flash-1017 maximum-performance results, 512 completion tokens, one RTX PRO 6000 unless marked, 2026-12-06; every value is from report 25 and is recorded with its recipe setup (workflow deepseek-v41-maxperf). These results were measured at 32,768 context on 2026-12-06, before the maximum-context rule: legacy lower-context diagnostics at 32,768 context, not current protocol results and not comparable like for like with the 1,048,576-context readings.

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

## DeepSeek V4.1 Flash-1214 at 1,048,576, single stream and near-1M prompt

DeepSeek V4.1 Flash-1214 single stream and near-1M prompt at the maximum 1,048,576-token context: Setup 13 NInfer-all 2026-12-15.1 cut build (192 of 384 routed experts a layer, 1214 DSpark 5 drafts, 8 lanes, one RTX PRO 6000) against Setup 12 Project Maya v1.2.19 Maya-XS (IQ1_S experts, DSpark on, default config parallel 1, RTX PRO 6000 + PRO 5000 pair, 0 routed experts on the CPU lane) (E05-H19 to E05-H22, E04-H13 to E04-H17). Setup 13 is a level-1 single-stream reading with an incomplete protocol measurement: no 512-token saturation ladder was measured on Setup 13's serve line (level 1 only), so no peak or half-rate point is named for it; the saturation ladder in Setup 14 is the separate many-user configuration (no drafter, host experts, 32 lanes) and does not cover Setup 13's config. Setup 13 loaded on attempt a1 ready in 12 s, weights 74.8 GiB, KV 8,388,608 tokens bf16 explicit (8 lanes x 1,048,576), VRAM 86,200 MiB of 97,887 MiB after load and probes, probes `4` and `2468` passed (E05-H19 Confirmed).

| setup | context | 512 tok/s mean (rounds) | 128 tok/s mean (rounds) | mean decode | quality | near-1M prompt | source |
|---|---:|---|---|---:|---|---|---|
| Setup 13 NInfer-all 2026-12-15.1, cut build, 1214 DSpark 5 drafts, 8 lanes, one RTX PRO 6000 | 1,048,576 | 110.33 (88.20 / 121.61 / 121.18) | 120.00 (119.77 / 119.87 / 120.36) | 117.08 at 512, 123.06 at 128 | 57/60 | 1,034,996 tokens answered 7391, completion 44, stop, wall 892.788 s, TTFT 892.395 s, 1,153.21 tok/s prefill, 109.41 tok/s decode | E05-H20, E05-H21, E05-H22 |
| Setup 12 Project Maya v1.2.19, Maya-XS, default config parallel 1, DSpark on, RTX PRO 6000 + PRO 5000 pair | 1,048,576 | 70.67 (62.25 / 73.11 / 76.66) | 76.42 (75.93 / 79.68 / 73.65) | 73.13 at 512, 77.91 at 128 | 59/60 | 1,034,996 tokens answered 7391, completion 27, stop, wall 392.906 s, TTFT 392.533 s, 2,624.8 tok/s prefill, 69.7 tok/s decode | E04-H14, E04-H15, E04-H17 |

Setup 13's level-1 reading 110.33 is 1.56x Setup 12's 70.67 at 512 at the same 1,048,576 context (Setup 13 measured at level 1 only, an incomplete protocol measurement with no 512-token saturation ladder on its serve line); NInfer has the faster prompt decode (109.41 against 69.7 tok/s) and Maya-XS the faster prefill (2,624.8 against 1,153.21 tok/s). Setup 13 scored 57/60 on the fixed 60-item set (misses q10 `750 grams`, q21 `420 km/h`, q59 no answer after 8,192 completion tokens), E05-H21 Confirmed; Setup 12 scored 59/60 (miss q10 `750 grams` against `750`), E04-H15 Confirmed. The legacy 32,768-context Setup 6 reading of 117.40 at 512 (100.58 at 128) and Maya-XS's 70.67 are cross-context and do not measure relative speed at the same context.

## DeepSeek V4.1 Flash-1214 on NInfer-all, saturation at 1,048,576

DeepSeek V4.1 Flash-1214 NInfer-all one-card cut build (192 of 384 routed experts a layer, 81,270,183,168 B; no drafter, 32 lanes, host experts with `--kv-capacity 1048576 --expert-residency host --expert-host-mib 131072 --cuda-graph`), saturation at 512 completion tokens, context 1,048,576 (the maximum trained context), one RTX PRO 6000, attempt m2 ready in 64 s, KV 33,554,432 tokens bf16 explicit (32 x 1,048,576), 75,922 MiB after probes and 76,498 MiB after the ladder, probes `4` and `2468` passed, three rounds per level, 189 requests, 0 failed (E05-H23). Peak aggregate mean 269.61 tok/s at level 32 (3.44x the level-1 aggregate mean 78.49; peak single round 275.89 tok/s at level 32 round 3); half-rate threshold 39.24 tok/s and half-rate point level 2 (level 4 at 38.90 tok/s is 0.34 below); first level below 90 percent of level 1 (70.64 tok/s) is level 2 (60.54), first below 50 percent is level 4 (38.90); E05-H23 Refuted (null) on the 4-lane half-rate bar while peak 3.44x clears 1.5x and 0 failed. Attempt m1 (device experts, 32 lanes) failed after 9 s: `DeepSeek-V4.1: the caches and checkpoints of 32 sequence(s) of 1048577 tokens need 28975 MiB beside 768 MiB for the workspace and CUDA graphs, and 27154 MiB are free after the weights; lower --max-concurrency or --max-context`; m3 and m4 were not attempted.

| level | requests | failed | aggregate tok/s mean | aggregate tok/s min | aggregate tok/s max | aggregate / level 1 | per-request tok/s mean | per-request tok/s median | per-request / level 1 | TTFT mean s | source |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 3 | 0 | 78.49 | 72.38 | 81.80 | 1.00x | 78.49 | 81.28 | 1.00x | 0.235 | E05-H23 |
| 2 | 6 | 0 | 121.06 | 108.46 | 127.38 | 1.54x | 60.54 | 63.66 | 0.77x | 0.167 | E05-H23 |
| 4 | 12 | 0 | 155.55 | 141.14 | 165.04 | 1.98x | 38.90 | 40.11 | 0.50x | 0.582 | E05-H23 |
| 8 | 24 | 0 | 215.81 | 204.92 | 222.67 | 2.75x | 26.99 | 27.48 | 0.34x | 0.440 | E05-H23 |
| 16 | 48 | 0 | 205.85 | 198.33 | 211.40 | 2.62x | 12.87 | 12.99 | 0.16x | 0.658 | E05-H23 |
| 32 | 96 | 0 | 269.61 | 257.98 | 275.89 | 3.44x | 8.43 | 8.59 | 0.11x | 1.013 | E05-H23 |

The aggregate curve is non-monotonic: level 16 (205.85) sits below level 8 (215.81) before level 32 reaches the peak (269.61). The legacy lower-context diagnostic Setup 8 ladder at 32,768 context is in the legacy table below.

## DeepSeek V4.1 Flash-1214 legacy setup ladder at 32,768

Legacy lower-context diagnostic, measured 2026-12-15 at 32,768 context before the maximum-context rule; not the current protocol result, and comparing these rows with the 1,048,576-context readings above is cross-context. DeepSeek V4.1 Flash-1214, full WaveCut 1214 IQ2_XXS build and its local cut to the 1017 Coder expert list (192 of 384 routed experts a layer, every expert on the card), NInfer-all 2026-12-15.1, 1017 winner flags, 512 tokens (E01-H1 to E01-H3, E02-H6 to E02-H11); the 1017 rows above were measured on NInfer 2026-12-03.2. Setup 6 single stream is 117.40 tok/s mean at 512 (rounds 113.08 / 120.00 / 119.12; 120.00 max; 100.58 at 128) and Setup 8 many users 278.9 mean / 290.9 max aggregate at 32 with half-rate point level 4 (half of the level-1 per-request mean 85.64 is 42.82; level 4 at 45.95 holds it, level 8 at 28.93 below); 57/60 cut (59/60 by value); Setup 6 79,268 MiB, Setup 8 72,678 MiB.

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

## DeepSeek V4.1 Flash-1214 on Project Maya, saturation

DeepSeek V4.1 Flash-1214 Maya-XS on Project Maya v1.2.19 (IQ1_S experts, Q6_K dense and n-gram tables, DSpark drafter on), RTX PRO 6000 + PRO 5000 pair, at the maximum 1,048,576-token context. Default config (parallel 1, no `--parallel`, DSpark on, 0 routed experts on the CPU lane in the E04 load): single stream 70.67 tok/s mean wall at 512 tokens (rounds 62.25 / 73.11 / 76.66; mean decode 73.13) and 76.42 at 128 (rounds 75.93 / 79.68 / 73.65; mean decode 77.91), 0 failed, 59/60 fixed set, a 1,034,996-token prompt answered 7391 in wall 392.906 s at TTFT 392.533 s (2,624.8 tok/s prefill, 69.7 tok/s decode) (E04-H13, E04-H14 Refuted, E04-H15 to E04-H17). Two saturation ladders at 512 completion tokens, three rounds per level, 189 requests, 0 failed each: the `--parallel 8` many-user variant (8 conversations at once, 556 routed experts on the CPU lane, 4.0 GB) first, then the default config (parallel 1, server queues conversations serially, 42 routed experts 0.3 GB on the CPU lane in the ladder load), which peaked at 74.13 tok/s and read 51.2 percent of the `--parallel 8` peak 144.78. Against Setup 6's legacy 117.40 at 32,768 context, 70.67 is cross-context; at the same 1,048,576 context the Setup 13 level-1 reading is 110.33 at 512 (1.56x; incomplete protocol measurement, no 512-token saturation ladder on Setup 13's serve line, so no peak or half-rate point is named for it).

`--parallel 8` ladder (E04-H18 Confirmed): peak aggregate mean 144.78 tok/s at level 16 (2.3473x the level-1 aggregate mean 61.68; peak single round 146.27 at level 16 round 2); half-rate threshold 30.84 tok/s and half-rate point level 4 (level 4 at 34.00 holds it, level 8 at 18.13 below); first level below 90 percent of level 1 (55.512 tok/s) is level 2 (50.57), first below 50 percent is level 8 (18.13); TTFT mean 0.305 / 0.172 / 0.315 / 0.679 / 14.444 / 42.968 s. The ladder ran on the `--parallel 8` variant and its level-1 aggregate mean 61.68 tok/s is not the default-config single-stream speed.

| level | aggregate tok/s mean | aggregate tok/s max | per-request tok/s mean | per-request / level 1 | TTFT mean s | source |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 61.68 | 64.39 | 61.68 | 1.0000 | 0.305 | E04-H18 |
| 2 | 98.95 | 99.34 | 50.57 | 0.8199 | 0.172 | E04-H18 |
| 4 | 135.10 | 139.29 | 34.00 | 0.5512 | 0.315 | E04-H18 |
| 8 | 143.34 | 146.17 | 18.13 | 0.2939 | 0.679 | E04-H18 |
| 16 | 144.78 | 146.27 | 13.63 | 0.2210 | 14.444 | E04-H18 |
| 32 | 143.51 | 145.18 | 9.40 | 0.1523 | 42.968 | E04-H18 |

Default config (parallel 1) ladder (E05-H24 Refuted (null) on the 1.5x peak bar while half-rate point level 4 holds and 0/189 failed): level 1 rounds 61.41 / 71.86 / 73.42, mean 68.89, 2.5 percent below the prior single-stream default reading 70.67; peak aggregate mean 74.13 tok/s at level 16 (1.076x the level-1 aggregate mean 68.89; peak single round 75.79 at level 4 round 1); half-rate threshold 34.45 tok/s and half-rate point level 4 (level 4 at 37.91 holds it, level 8 at 24.86 below); first level below 90 percent of level 1 (62.00 tok/s) is level 2 (54.82), first below 50 percent is level 8 (24.86); TTFT mean 0.308 / 3.563 / 10.563 / 24.581 / 51.860 / 109.542 s (min 0.037 s, max 220.654 s at level 32). All 18 rounds completed and the CSV held 189 rows with 0 failed; `bench_saturation.py` then hit `OSError: [Errno 28] No space left on device` in `write_markdown` once because another workflow's `/tmp/.Trash-1000` held 89 GB; the markdown was regenerated from the complete CSV (E05-H24).

| level | requests | failed | aggregate tok/s mean | aggregate tok/s min | aggregate tok/s max | aggregate / level 1 | per-request tok/s mean | per-request tok/s median | per-request / level 1 | TTFT mean s | source |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 3 | 0 | 68.89 | 61.41 | 73.42 | 1.00x | 68.89 | 71.86 | 1.00x | 0.308 | E05-H24 |
| 2 | 6 | 0 | 73.76 | 70.99 | 75.37 | 1.07x | 54.82 | 52.55 | 0.80x | 3.563 | E05-H24 |
| 4 | 12 | 0 | 72.60 | 70.81 | 75.79 | 1.05x | 37.91 | 30.33 | 0.55x | 10.563 | E05-H24 |
| 8 | 24 | 0 | 72.66 | 71.77 | 73.46 | 1.05x | 24.86 | 16.48 | 0.36x | 24.581 | E05-H24 |
| 16 | 48 | 0 | 74.13 | 73.37 | 74.88 | 1.08x | 15.44 | 8.79 | 0.22x | 51.860 | E05-H24 |
| 32 | 96 | 0 | 72.67 | 71.95 | 73.34 | 1.05x | 9.06 | 4.41 | 0.13x | 109.542 | E05-H24 |

## DeepSeek V4.1 Flash-1017 context window

DeepSeek V4.1 Flash-1017 context-window trials, 2026-12-06; passkey at 50 percent depth, one request per configuration (report 26).

| configuration | context | request tokens | passkey | first-token wait | decode tok/s |
|---|---:|---:|---|---:|---:|
| Strata 0.2.13.1 (engine 0.1.59), ISTA 2.00, two cards, dspark on | 262,144 | 160,062 | correct | 87.5 s | 79.8 |
| Strata 0.2.13.1 (engine 0.1.59), ISTA 2.00, one card, dspark on | 262,144 | 160,062 | correct | 70.7 s | 89.7 |
| Strata 0.2.13.1 (engine 0.1.59), ISTA 2.00, two cards, dspark on | 524,288 | 320,052 | correct | 190.3 s | 72.8 |
| NInfer 2026-12-03.2, WaveCut IQ1_M 1.75, one card, bf16 KV | 524,288 | 320,052 | correct | 166.1 s | 98.7 |

## DeepSeek V4.1 Flash-1017 working comfort

DeepSeek V4.1 working comfort, 512 completion tokens; the ranking criterion the Star Colonel set on 2026-12-05: for one user the single-stream mean as close to 100 tok/s as possible, for many users per-request speed that holds as requests are added (mean tok/s unless marked). The local rows are legacy lower-context diagnostics at 32,768 context, measured before the maximum-context rule; not current protocol results and not comparable like for like with the 1,048,576-context readings; the hosted API row is a reference only.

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

## DeepSeek V4.1 Flash-1017 publisher quality per build

DeepSeek V4.1 publisher quality per build, ISTA-DASLab model card read 2026-12-05, reasoning effort 50; publisher figures, not measured here (Unsloth disputes the 2.00 figures).

| variant | bpw | AIME25 | GPQA-D | LCB v6 | task average | recovery | card note |
|---|---|---|---|---|---|---|---|
| base (FP8 / FP4) | n/a | 100.00 | 90.91 | 89.71 | 93.54 | 100.0% | - |
| GSQ-RCO IQ1_M | 1.75 | 100.00 | 88.38 | 88.57 | 92.32 | 98.7% | smallest |
| GSQ-RCO IQ2_XXS | 2.00 | 100.00 | 90.91 | 89.71 | 93.54 | 100.0% | recommended; closest to the base model |
| GSQ-RCO IQ2_XS | 2.25 | 100.00 | 90.40 | 89.71 | 93.37 | 99.8% | - |

## Decision models on JevBench

Decision models scored on the 231 JevBench public items (72 original, 48 easy, 111 hard), one decision per item; accuracy, ECE, Brier and NLL from `decision_bench evaluate`, p50 latency, batch-64 throughput and VRAM from the run checkpoints; card per row as listed (decision campaign, 2026-12-09 to 2026-12-10).

| Model | Accuracy | ECE | Brier | NLL | p50 ms | dps at 64 | VRAM MiB | Card | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| AutoTrust Decider Pro Vision 27B v1.1 | 0.8615 | 0.0405 | 0.1670 | 0.2817 | 154.38 | 13.86 | 93,511 | RTX PRO 6000 96 GB (index 1) | `measure/results.md` |
| basal-3.0-max-FP8 | 0.8268 | 0.0521 | 0.2287 | 0.4063 | 34.6 | 10.34 | 23,039 | RTX PRO 5000 72 GB (index 2); 24 GB fit projected, not measured | `basal/results.md` |
| decider-35b-a3b NVFP4 | 0.8182 | 0.0661 | 0.2578 | 0.4620 | 29.04 | 86.62 | 87,671 | RTX PRO 6000 96 GB (index 1) | `measure/results.md` |
| basal-3.0-mini-FP8 | 0.8009 | 0.0740 | 0.2595 | 0.4510 | 16.9 | 20.83 | 11,923 | RTX PRO 5000 72 GB (index 2) | `basal/results.md` |
| decider-2b | 0.7792 | 0.0841 | 0.3589 | 2.2576 | 12.76 | 34.20 | 13,399 | RTX PRO 5000 72 GB (index 2) | `measure/results.md` |
| **Jev-Style 2B v4** | 0.7489 | 0.0799 | 0.2989 | 0.4989 | 12.45 | 38.27 | 8,069 | RTX PRO 5000 72 GB (index 2); 24 GB run p50 16.5 ms | `measure/results.md`, `twentyfour-gb/summary-jev-style-2b-v4-24gb.json` |

## Hallucination fine-tuned specialists

Hallucination fine-tuned specialists, 2B arms on the 120,000-row groundrails pool (72,003 train, 17,938 dev, 12,090 cal, 17,969 test), one RTX PRO 5000 72 GB; coverage is the cal-picked threshold applied to test (decision campaign, 2026-12-10).

| Arm | Card | Test accuracy | ECE raw / fitted | Coverage at 1% / 5% / 10% | JevBench accuracy | JevBench ECE | Source |
|---|---|---:|---:|---|---:|---:|---|
| jevstyle-sharp | RTX PRO 5000 72 GB (index 2) | 0.8561 | 0.0443 / 0.0060 | 0.1687 / 0.6054 / 0.8521 | 0.5281 | 0.1350 | `hallu-eval/results.md`, `results.json` |
| jevstyle-smooth | RTX PRO 5000 72 GB (index 2) | 0.8536 | 0.0365 / 0.0131 | 0.1180 / 0.5912 / 0.8492 | 0.5498 | 0.1832 | `hallu-eval/results.md`, `results.json` |
| decider-sharp | RTX PRO 5000 72 GB (index 2) | 0.8540 | 0.0036 / 0.0052 | 0.1429 / 0.5829 / 0.8506 | 0.6277 | 0.0964 | `hallu-eval/results.md`, `results.json` |
| decider-smooth | RTX PRO 5000 72 GB (index 2) | 0.8433 | 0.0191 / 0.0088 | none / 0.4053 / 0.8236 | 0.3550 | 0.5439 | `hallu-eval/results.md`, `results.json` |
| jevstyle-brier-primary | RTX PRO 5000 72 GB (index 2) | 0.8560 | 0.0449 / 0.0064 | 0.1250 / 0.5956 / 0.8369 | 0.5455 | 0.1335 | `hallu-eval/results.md`, `results.json` |

## Basal-3.0 fine-tune

Basal-3.0 fine-tune, same 17,969 test rows on the RTX PRO 5000 72 GB, fitted ECE from one temperature on the 12,090 cal rows; sharp arm on seeded 16,000-row subsample (E03-H16, 2026-12-11), full-data combine on full 72,003-row pool, 64,879 rows kept, 8,110 steps, `--sort-within-step --compile` (E03-H30, 2026-12-14); max gated and base-scored, not trained.

| Arm | Test accuracy | ECE raw / fitted | Brier | NLL | JevBench accuracy | JevBench ECE | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| basal-3.0-mini base | 0.7465 | 0.1601 / 0.0187 | 0.4046 | 0.7152 | 0.8052 | 0.0848 | `basal-ft/results.md`, `results.json` |
| basal-3.0-mini sharp | 0.8366 | 0.0743 / 0.0375 | 0.2475 | 0.4047 | 0.7792 | 0.0875 | `basal-ft/results.md`, `results.json` |
| basal-3.0-max base | 0.7638 | 0.1584 / 0.0255 | 0.3838 | 0.6807 | 0.8312 | 0.0533 | `basal-ft/results.md`, `results.json` |
| basal-3.0-mini full-data combine (E03-H30, 2026-12-14) | 0.851244 | 0.077301 / 0.028703 | 0.229727 | 0.389162 | 0.757576 | 0.095167 | `basal-full-data/score.json`, `compare-full.json` |

## Quantized specialists

Quantized specialists, 17,969 held-out test rows, drop in accuracy points against bf16; decider arms on RTX PRO 6000 96 GB, jevstyle arms on RTX PRO 5000 72 GB; decider-gptq and jevstyle-torchao-int8w8a8 ran with CUDA graphs off, so their p50 is not comparable (source `quant/results.md`, E02-H9 to E02-H12, 2026-12-10).

| Arm | Card | Accuracy | ECE raw / fitted | p50 ms | Drop vs bf16 | Source |
|---|---|---:|---:|---:|---:|---|
| decider-fp8-native | RTX PRO 6000 96 GB (index 1) | 0.852802 | 0.004274 / 0.006087 | 18.90 | 0.1169 / +0.000721 | `quant/results.md` |
| decider-fp8-vllm | RTX PRO 6000 96 GB (index 1) | 0.853971 | 0.003683 / 0.006267 | 32.28 | 0.0000 / +0.000130 | `quant/results.md` |
| decider-torchao-int8w8a16 | RTX PRO 6000 96 GB (index 1) | 0.853804 | 0.004108 / 0.005943 | 23.58 | 0.0167 / +0.000555 | `quant/results.md` |
| decider-torchao-mxfp8 | RTX PRO 6000 96 GB (index 1) | 0.853526 | 0.004417 / 0.005686 | 27.99 | 0.0445 / +0.000864 | `quant/results.md` |
| jevstyle-torchao-int8w8a8 | RTX PRO 5000 72 GB (index 2) | 0.855139 | 0.043733 / 0.005194 | 787.87 | 0.0946 / -0.000596 | `quant/results.md` |
| decider-torchao-nvfp4 | RTX PRO 6000 96 GB (index 1) | 0.848851 | 0.015502 / 0.014727 | 76.82 | 0.5120 / +0.011949 | `quant/results.md` |
| decider-gptq | RTX PRO 6000 96 GB (index 1) | 0.849018 | 0.017210 / 0.007701 | 153.69 | 0.4953 / +0.013657 | `quant/results.md` |
| decider-nf4 | RTX PRO 6000 96 GB (index 1) | 0.832434 | 0.032313 / 0.021959 | 19.41 | 2.1537 / +0.028760 | `quant/results.md` |
| decider-awq | RTX PRO 6000 96 GB (index 1) | 0.823919 | 0.040656 / 0.021271 | 36.67 | 3.0052 / +0.037103 | `quant/results.md` |
| jevstyle-nf4 | RTX PRO 5000 72 GB (index 2) | 0.853526 | 0.044706 / 0.005651 | 22.27 | 0.2560 / +0.000378 | `quant/results.md` |
| jevstyle-torchao-nvfp4 | RTX PRO 5000 72 GB (index 2) | 0.852635 | 0.045576 / 0.002345 | 96.60 | 0.3450 / +0.001247 | `quant/results.md` |

## Smallest working CPU build of jevstyle-sharp

Smallest working CPU build of jevstyle-sharp, E06, 2026-12-14 to 2026-12-15: weight arms are GPU simulations (torchao 0.18.0 fake quantization of the 186 decoder linears, int8 dynamic per-token activations, float32), 17,969 test rows, 0 failures; CPU rows are served builds on the Threadripper PRO 7975WX at 32 threads, single stream, p50/p90 over the 2,000-row latency sample, busy host; floors accuracy >= 0.836085 and raw ECE <= 0.064329, p50 bar 638.68 ms (sources `qat-cpu/score.json`, `qat-cpu/int1p25/score.json`, `smallest-cpu/ladder.json`, `smallest-cpu/accuracy.json`, `smallest-cpu/timing.json`, `qat-cpu/vllm.json`).

| Arm | Runtime | Accuracy | Raw ECE | p50 ms | p90 ms | Size | Verdict |
|---|---|---:|---:|---:|---:|---|---|
| PTQ int4 linears | GPU simulation | 0.853025 | 0.045215 | - | - | - | passes the floors (E06-H31 control) |
| PTQ int4 linears, Q2_K embedding | GPU simulation | 0.851522 | 0.046087 | - | - | embedding 166,871,040 B | passes, smallest rung (E06-H36 Confirmed) |
| QAT int4 | GPU simulation | 0.848684 | 0.043504 | - | - | - | below PTQ int4 (E06-H31 Refuted) |
| QAT int2 / PTQ int2 | GPU simulation | 0.770215 / 0.580834 | 0.051967 / 0.045177 | - | - | - | below the accuracy floor (E06-H32 Refuted) |
| QAT 1.25-bit / PTQ 1.25-bit | GPU simulation | 0.733764 / 0.596583 | 0.034604 / 0.020398 | - | - | - | below the accuracy floor (E06-H35 Refuted) |
| PTQ int4 Q4_0 linears, Q2_K embedding, GGUF | ik_llama.cpp 84f7631a, `--rtr` | 0.851188 | 0.046452 | 453.56 | 902.63 | 952,180,992 B | CPU winner (E06-H37 Confirmed) |
| The same GGUF on AWS Lambda arm64, 3,538 MB (about 2 vCPU, Neoverse V1), 3 threads, rows 1-105 of the sample | ik_llama.cpp 84f7631a, `--rtr`, container image | not run on the full test; 105 of 105 top-1 with x86 | - | 6,075.7 | 26,636.6 | 952,180,992 B | recorded: 22.81 times the x86 time of the same row (median), 0 failures, 0.504 USD per 1,000 checks (derived); at 10,240 MB (6 vCPU, Neoverse N1) p50 6,636.3 ms over rows 1-20 (E06-H38 Confirmed) |
| QAT int4, MatMulNBits accuracy_level 4 | ONNX Runtime 1.32.0 | not run on the full test | - | 1,375.79 | 2,726.10 | graph data 2,894,376,960 B | above the p50 bar (E06-H33 Refuted) |
| QAT int4, MatMulNBits accuracy_level 0 | ONNX Runtime 1.32.0 | not run on the full test | - | 1,658.59 | 3,250.94 | graph data 2,894,376,960 B | above the p50 bar (E06-H33 Refuted) |
| PTQ int4 W4A8 | vLLM CPU (source d27e3d87f) | not run | - | not timed | - | - | x86 int4 kernel single-threaded for M > 1, 1.64 s at M=64 against 0.127 s bf16 (E06-H34 Refuted) |
| bf16 (recipe Setup 5) | jev-style 0.6.3 torch CPU float32 | 0.856419 | 0.044603 | 1,277.36 | 2,542.47 | 4.43 GB | the CPU control; p50 and p90 over the 17,969 test rows |

## Basal quantization round

Basal quantization round, both basal-3.0 sizes, same 231 JevBench public items, all 14 builds scored 231 of 231; RTX PRO 5000 72 GB (index 2), basal-serve 3.0.3 (source `basal-quant/results.md`, 2026-12-11). Drop is bf16 accuracy minus the arm's, in points (items), positive means arm is worse; ECE rise is arm raw ECE minus bf16's. `sim-` arms hold 4-bit-valued weights in bf16 on bf16 kernels: quality only, no memory or speed claim. Real `nvfp4` is `--mode nvfp4` (torchao W4A4), not weight-only, not counted toward E02-H14.

| Build | Kind | Accuracy | Drop points (items) | Raw ECE (rise) | Brier | NLL | Top-answer agreement | p50 ms | Decisions/s, conc. 64 | VRAM after load MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| max-bf16 | real | 0.8312 | reference | 0.0533 (reference) | 0.2324 | 0.4198 | self | 61.72 | 6.62 | 26,427 |
| max-fp8 | real | 0.8268 | +0.43 (+1) | 0.0521 (-0.0011) | 0.2287 | 0.4063 | 0.9784 | 34.74 | 10.19 | 23,039 |
| max-nvfp4 | real W4A4 | 0.8182 | +1.30 (+3) | 0.0646 (+0.0114) | 0.2389 | 0.4205 | 0.9524 | 29.06 | 11.21 | 15,237 |
| max-sim-rtn-int4 | simulated | 0.8355 | -0.43 (-1) | 0.0462 (-0.0071) | 0.2171 | 0.3935 | 0.9307 | not claimed | not claimed | not claimed |
| max-sim-nvfp4 | simulated | 0.8052 | +2.60 (+6) | 0.0681 (+0.0148) | 0.2444 | 0.4260 | 0.9697 | not claimed | not claimed | not claimed |
| max-sim-nf4 | simulated | 0.8312 | +0.00 (+0) | 0.0572 (+0.0040) | 0.2271 | 0.3993 | 0.9610 | not claimed | not claimed | not claimed |
| max-sim-gptq-int4 | simulated | 0.8139 | +1.73 (+4) | 0.0613 (+0.0081) | 0.2388 | 0.4178 | 0.9437 | not claimed | not claimed | not claimed |
| mini-bf16 | real | 0.8052 | reference | 0.0848 (reference) | 0.2599 | 0.4556 | self | 26.11 | 13.85 | 14,009 |
| mini-fp8 | real | 0.8009 | +0.43 (+1) | 0.0740 (-0.0108) | 0.2595 | 0.4510 | 0.9740 | 18.22 | 20.64 | 11,923 |
| mini-nvfp4 | real W4A4 | 0.7922 | +1.30 (+3) | 0.0847 (-0.0001) | 0.2709 | 0.4685 | 0.9827 | 20.53 | 20.76 | 10,791 |
| mini-sim-rtn-int4 | simulated | 0.4675 | +33.77 (+78) | 0.1298 (+0.0450) | 0.6651 | 1.2572 | 0.4719 | not claimed | not claimed | not claimed |
| mini-sim-nvfp4 | simulated | 0.7965 | +0.87 (+2) | 0.0754 (-0.0094) | 0.2776 | 0.4801 | 0.9567 | not claimed | not claimed | not claimed |
| mini-sim-nf4 | simulated | 0.7835 | +2.16 (+5) | 0.0766 (-0.0082) | 0.2673 | 0.4602 | 0.9437 | not claimed | not claimed | not claimed |
| mini-sim-gptq-int4 | simulated | 0.7965 | +0.87 (+2) | 0.0587 (-0.0261) | 0.2622 | 0.4533 | 0.9654 | not claimed | not claimed | not claimed |
