# Recipes

A recipe is the state of the art for one model on this workstation: the best setup measured here for each workload, and every other setup measured here with its numbers and a status (winner for a workload, recorded, not recommended). A publisher's number from other hardware is context, never the state of the art.

One file per model in `models/`, every file in the format of [`TEMPLATE.md`](TEMPLATE.md); the parts that serve every model live in `shared/`. Experiments name the recipe setup they try to beat as the control; a win replaces the winner, a loss goes under "Tested, no gain". Edit recipes only here; the my-gpu skill gets exact copies through `/export-as-skill`.

## Model recipes

- [DeepSeek V4.1 Flash-1017](models/deepseek-v41-flash-1017.md) - 763B MoE with 16B active; single user NInfer Coder IQ2_XXS at 114.05 tok/s mean at 512 tokens; many users NInfer Coder K2 at 45.3 / 28.80 tok/s per request at 4 / 8 and 291.9 mean aggregate at 32; general builds WaveCut IQ1_M 85.50 single and 36.2 / 26.7 many-user (2026-12-06, report 25)
- [DeepSeek V4.1 Flash-1214](models/deepseek-v41-flash-1214.md) - the newer 763B MoE release with NInfer-all 2026-12-15.1; single user 117.40 tok/s mean at 512 tokens on the WaveCut IQ2_XXS build cut here to the 1017 Coder expert list, 2.9 percent above the 1017 Coder's 114.05; many users 28.93 tok/s per request at 8 and 278.9 mean aggregate at 32 on the cut; full build 74.77 tok/s fresh and 98.60 warm at 3 drafts; 57/60 fixed set; 8 of 8 harness runs on the full build, median 701.5 s (2026-12-15)
- [Qwen 4 35B-A3B](models/qwen4-35b-a3b.md) - 56.8B MoE with 3B active; vLLM pip nightly FP8 under the booking-shim forwarder at 269.92 tok/s for one user and 253.15 at 128, 60/60 fixed-set quality and a saturation ladder of 261.1 / 448.6 / 817.5 / 1444.0 / 2089.5 / 3047.4 mean aggregate at 1 / 2 / 4 / 8 / 16 / 32 lanes with 96.7 per request at 32 and half-rate 16 lanes (E01-H14); llama.cpp b12977 Q4_K_M keeps the agentic rate and the fallback role, with MTP 3 at 187.6 tok/s, 193.3 mean aggregate at 32 lanes on one slot, 60/60 and 5 of 8 agentic runs; the FP8 build serves under the per-process forwarder (2026-12-08, report 30)
- [Qwen3.8-Flash-Next](models/qwen38-flash-next.md) - 180B hybrid MoE; Strata IQ3_S at 187.1 tok/s for one user, and the FreeToken setup that passed the E30 agent trial, the Star Colonel's recommendation
- [GLM-5.3-Flash](models/glm-53-flash.md) - 321B MoE with 16.7-18B active; EXL3 3.05 bpw on the PRO 6000 + PRO 5000 pair at 81.40 tok/s mean at 512 tokens and 80.12 at 128, 60/60 fixed-set quality; the highest kept configuration, 1.40x below the served DeepSeek V4.1's 114.05 (2026-12-09)
- [Jev-Style 2B v4](models/jev-style-2b-decision-v4.md) - 2.21B typed decision model (choice/noul/score); jev-style 0.6.3 torch bf16 at 0.7489 JevBench accuracy, 0.0799 ECE, 12.45 ms p50 and 38.27 decisions/s at batch 64 in 8,069 MiB; 231/231 at 16.5 ms on the 24 GB card; the campaign's primary (2026-12-10)
- [Jev-Style 2B hallucination fine-tune](models/jev-style-2b-hallucination-finetune.md) - binary claim-support specialist on the groundrails 120,000-row pool; jevstyle-sharp 0.8561 accuracy and 0.0443 ECE (+15.30 points over base, no unseen-source drop), decider-sharp 0.0036 ECE with a 12.3-point unseen-source drop (2026-12-10)
- [gpt-oss-120b](models/gpt-oss-120b.md) - 120B MoE in native MXFP4; 242 tok/s one user and 387 aggregate at 8 slots on the PRO 6000, with expert spill on the 24 GB card
- [NVIDIA-Nemotron-3.5-Transcribe-30B-A4B](models/nemotron-35-transcribe-30b-a4b.md) - 30B MoE speech transcription; 4.19x real time in bf16 on the PRO 5000, word-level timestamps from the same run
- [mmBERT-base](models/mmbert-base.md) - 150M encoder; MXFP8 record 771k tok/s, int8-dynamic 748k, flex_attention 701k at s1024, AOTI `.pt2` 747k with no JIT warmup
- [bge-m3](models/bge-m3.md) - 560M encoder; fp8-dynamic + compile at 386,240 tok/s (1.33x compiled bf16)
- [XLM-R base](models/xlm-roberta-base.md) - 278M encoder, the fp8-versus-int8 crossover probe; fp8-dynamic at 1,234,927 tok/s
- [mDeBERTa-v3-base-mnli-xnli](models/mdeberta-v3-base-mnli-xnli.md) - 280M NLI cross-encoder; bf16 + compile at 549,606 tok/s, quantization does not help this architecture
- [Qwen2.5-0.5B-Instruct](models/qwen25-05b-instruct.md) - 630M dense; llama.cpp Q4_K_M 584.27 tok/s for one user, vLLM fp8 20,125 aggregate at batch 64, and the Q8_0 draft for copy-work speculation
- [Qwen2.5-7B-Instruct](models/qwen25-7b-instruct.md) - 7.6B dense; vLLM GPTQ-Int4 224.36 tok/s one user and 9,355.40 aggregate at batch 128, llama.cpp Q4_K_M 212.85 / 3,316.53
- [Qwen2.5-72B-Instruct](models/qwen25-72b-instruct.md) - 73B dense; llama.cpp Q4_K_M 28.5 tok/s one user, vLLM FP8 275 tok/s at batch 16, uneven PP-2 831.8 tok/s at batch 64
- [Qwen3-8B](models/qwen3-8b.md) - 8B dense; vLLM NVFP4 12,528 tok/s at batch 128, and the EAGLE-3 head at 2.11x on prose
- [Qwen3-30B-A3B](models/qwen3-30b-a3b.md) - 30.5B MoE with 3.3B active; llama.cpp Q4_K_M 282.98 tok/s one user, vLLM FP8 9,433 tok/s aggregate at batch 128
- [Mistral-Large-Instruct-2407](models/mistral-large-instruct-2407.md) - 123B dense, Q6_K 100.6 GB; uneven layer split over two cards at 11.2 tok/s

## Shared recipes

- [Toolchain env](shared/toolchain-env.md) - the conda-forge CUDA and gcc environment that lets vLLM and Triton compile sm_120 kernels on this host
- [llama.cpp CUDA build](shared/llamacpp-build.md) - the reproducible llama.cpp source build for a host with no system toolchain
- [Claude Code launcher](shared/claude-code-launcher.md) - the launcher template that runs Claude Code against a local model serving the Anthropic Messages API
- [Speculative decoding](shared/speculative-decoding.md) - the two configurations that pay, a trained EAGLE-3 head and verbatim-copy output, and the closure of every other case

## Old recipe ids

Reports, acceptance criteria and defects written before this layout name the old ids r0 to r15. Each id resolves as follows; "cross-model doc" is [`../quantized-inference-sota.md`](../quantized-inference-sota.md), where the rule that holds across models now lives.

| Old id | New file or files | Also in the cross-model doc |
|---|---|---|
| r0 | [shared/toolchain-env.md](shared/toolchain-env.md) | - |
| r1 | [models/mmbert-base.md](models/mmbert-base.md) | the format-by-size rule: int8-dynamic below ~280M, fp8-dynamic above |
| r2 | [models/mmbert-base.md](models/mmbert-base.md) | the s1024 regime rule: bf16 + flex_attention, quantization does not stack |
| r3 | [models/mmbert-base.md](models/mmbert-base.md) | - |
| r4 | [models/qwen3-8b.md](models/qwen3-8b.md), [models/qwen25-7b-instruct.md](models/qwen25-7b-instruct.md), [models/qwen25-72b-instruct.md](models/qwen25-72b-instruct.md) | the quant ladder order, prefix caching, fp8 KV and DeepGEMM rules |
| r5 | [models/qwen25-7b-instruct.md](models/qwen25-7b-instruct.md), [models/qwen25-72b-instruct.md](models/qwen25-72b-instruct.md) | slot scaling, KV q8_0, the Q4 batch dip and the engine-switch rule |
| r6 | [models/gpt-oss-120b.md](models/gpt-oss-120b.md), [models/qwen3-30b-a3b.md](models/qwen3-30b-a3b.md) | the active-param law, the VRAM spill rule (at or below ~90%) and never dual-card MoE |
| r7 | [models/mistral-large-instruct-2407.md](models/mistral-large-instruct-2407.md), [models/qwen25-72b-instruct.md](models/qwen25-72b-instruct.md) | the no-P2P laws and the replication rule |
| r8 | [shared/speculative-decoding.md](shared/speculative-decoding.md), [models/qwen3-8b.md](models/qwen3-8b.md), [models/qwen25-7b-instruct.md](models/qwen25-7b-instruct.md), [models/qwen25-05b-instruct.md](models/qwen25-05b-instruct.md) | - |
| r9 | [shared/llamacpp-build.md](shared/llamacpp-build.md), [models/qwen25-05b-instruct.md](models/qwen25-05b-instruct.md), [models/qwen25-7b-instruct.md](models/qwen25-7b-instruct.md) | - |
| r10 | [models/qwen38-flash-next.md](models/qwen38-flash-next.md) | - |
| r11 | [models/qwen38-flash-next.md](models/qwen38-flash-next.md) | - |
| r12 | [shared/claude-code-launcher.md](shared/claude-code-launcher.md), [models/qwen38-flash-next.md](models/qwen38-flash-next.md) | - |
| r13 | [models/qwen38-flash-next.md](models/qwen38-flash-next.md) | - |
| r14 | [models/nemotron-35-transcribe-30b-a4b.md](models/nemotron-35-transcribe-30b-a4b.md) | - |
| r15 | [models/deepseek-v41-flash-1017.md](models/deepseek-v41-flash-1017.md) | - |

The exported skill carries exact copies of these recipes; their evidence links are repository-relative and resolve in this repository, not under the skill directory.
