# Acceptance Criteria

**Canonical Acceptance Criteria Document**

Acceptance criteria for the gpu-benchmark project.

## Authors

- `@kj` Konrad Jelen
- `@cc` Claude Code

## Serving `SERVE`

The inference engine, its endpoint and the model it serves

- [x] `ACC-SERVE-1` **Qwen3.8-Flash-Next served over an OpenAI-compatible endpoint** - CRITICAL; a local endpoint answers /v1/chat/completions with Qwen3.8-Flash-Next and returns a finite, non-empty completion
  - evidence: 2026-09-13 POST /v1/chat/completions on 127.0.0.1:8011, model qwen38-flash-next, returned content 'ready' with finish_reason stop and 28 completion tokens
  - test: curl the endpoint with a one-line prompt and assert a non-empty choices[0].message.content
  - test-tags: FUNCTIONAL, MANUAL
  - mechanism: 2026-09-02T08:04:00Z @kj vLLM nightly 0.28.1rc1.dev284+gc00091e02 patched with PR 54129 is the only vLLM that can do this - main registers Qwen4Exp but ships no PLE offload, and without offload the checkpoint exceeds the card; SGLang main has no qwen4_exp model file at all, so it is not a candidate
  - log: 2026-09-02T08:04:00Z @kj added
  - log: 2026-09-13T10:34:13Z @kj closed
- [x] `ACC-SERVE-2` **Weights are 4-bit quantized** - HIGH; the served checkpoint is a 4-bit quantization of Qwen3.8-Flash-Next, not fp8 or bf16
  - evidence: 2026-09-15 FreeToken run, logs/e30-freetoken-serve.log:2,18 and recipe r11: served checkpoint 7b719225242aacd3dbd3f9407468c2ee9a9d2594 has quantization_config quant_method=modelopt quant_algo=NVFP4 4-bit float group size 16; MoE experts nvfp4 via triton
  - test: read the served model's quantization config and assert a 4-bit scheme (NVFP4 or a Q4-class GGUF)
  - test-tags: FUNCTIONAL
  - mechanism: 2026-09-02T08:04:18Z @kj the bf16 release is 335 GiB against 119.5 GiB of total VRAM, so 4-bit is the capacity enabler rather than a speed choice; the per-layer-embedding table is the exception and may sit at FP8, since PR 53899 states NVFP4 PLE is not supported for offload
  - log: 2026-09-02T08:04:18Z @kj added
  - log: 2026-12-03T11:43:40Z @kj closed: closed on the 2026-09-15 FreeToken run

## Context window `CTX`

The usable context length and how it is reached

- [-] `ACC-CTX-3` **Native 262,144-token context without RoPE scaling** - HIGH; the endpoint accepts a 262,144-token request and no YaRN or other RoPE scaling is configured
  - test: start the server with the native window and assert max_model_len is 262144 and rope_type is not yarn
  - test-tags: FUNCTIONAL
  - mechanism: 2026-09-02T08:04:18Z @kj the model card warns that all open-source frameworks implement static YaRN, so a scaling factor set for long contexts degrades shorter ones; the user chose the stock window, so scaling stays off
  - log: 2026-09-02T08:04:18Z @kj added
  - log: 2026-12-04T02:19:51Z @kj rejected: Star Colonel's decision 2026-12-04: DeepSeek first, Qwen out for now; no full 262,144-token request is planned. Reopen when Qwen returns to scope.

## Capacity `CAP`

How the model is made to fit the available VRAM

- [x] `ACC-CAP-4` **Model fits without disturbing the Ada card's foreign workload** - CRITICAL; the deployment runs on the Blackwell cards only; GPU index 2 (RTX 5000 Ada) is never allocated
  - evidence: serve_vllm.sh pins CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1; the model runs on P6 alone at 89,782 MiB and GPU index 2 read 889 MiB while serving, the same 889 MiB it held before launch
  - test: read nvidia-smi and torch mem_get_info on index 2 before and after startup and assert no change attributable to this process
  - test-tags: MANUAL
  - mechanism: 2026-09-02T08:04:18Z @kj index 2 carries a foreign workload that must not be touched, and it is sm_89 so it has no FP4 tensor cores and cannot run an NVFP4 checkpoint anyway; vLLM also refuses to mix compute capabilities across ranks
  - log: 2026-09-02T08:04:18Z @kj added
  - log: 2026-09-13T10:34:13Z @kj closed

## Performance `PERF`

Throughput and latency for the intended single-user workload

- [x] `ACC-PERF-5` **Single-stream decode stays in the reported band** - MEDIUM; batch-1 decode reaches at least 60 tok/s at the native window with the embedding table off-card
  - evidence: 2026-09-15 FreeToken run, logs/e30-freetoken-serve.log:145-146 and recipe r11:29: batch-1 decode 87.2 tok/s median over three 4,096-token outputs at ~4.2k context on the server configured at the native 262,144 window
  - test: run a single-stream generation of 128 tokens and report tok/s, comparing against the fully-resident case where it fits
  - test-tags: FUNCTIONAL
  - mechanism: 2026-09-02T08:05:21Z @kj the per-layer-embedding table is an embedding lookup, so offloading it costs tens of KB per token rather than whole expert matrices, and third-party runs on this same card measured 87.3 tok/s mmapped against ~87 resident; only 6B of 125B parameters are active per token
  - log: 2026-09-02T08:05:21Z @kj added
  - log: 2026-12-03T11:43:47Z @kj closed: closed on the 2026-09-15 FreeToken run
- [x] `ACC-PERF-6` **Server is tuned for one user, not for throughput** - MEDIUM; prefix caching is on and concurrency limits are set for a single stream rather than for aggregate throughput
  - evidence: 2026-09-15 FreeToken run, logs/e30-freetoken-serve.log:2,14 and recipe r11:32: radix prefix caching on (resolved cache_type hybrid_radix), max_running_req=4, 98.4% of 7.67M prompt tokens served from the cache
  - test: inspect the launch flags and assert prefix caching enabled and a low max concurrent sequence count
  - test-tags: MANUAL
  - mechanism: 2026-09-02T08:05:21Z @kj the campaign's law is that batching is the first-order throughput lever and irrelevant to one user, while prefix caching gives 4.26x wall-clock and 12.5x lower time-to-first-token on shared prefixes; MTP speculative decoding is the natural single-user lever but is reported to fail startup at the full 262,144 window
  - log: 2026-09-02T08:05:21Z @kj added
  - log: 2026-12-03T11:43:47Z @kj closed: closed on the 2026-09-15 FreeToken run

## DeepSeek V4.1 `DSV`

Serving DeepSeek V4.1 Flash-1017 on this workstation

- log: 2026-12-03T10:55:41Z @kj category created

- [x] `ACC-DSV-7-RESEARCH-NOTE` **Dated research revision names llama.cpp, Strata and SGLang status** - HIGH; The research note carries a 2026-12-03 revision with the status of llama.cpp, Strata and SGLang for DeepSeek V4.1 Flash-1017 and its sources
  - evidence: grep found 'Revised 2026-12-03' at line 3 and the engine table at lines 48-54 naming llama.cpp, Strata and SGLang (27/13/10 hits)
  - test: grep the note for the date and the three engine names
  - test-tags: MANUAL
  - log: 2026-12-03T10:55:41Z @kj added
  - log: 2026-12-03T21:43:31Z @kj closed: checked the 2026-12-03 revision
- [-] `ACC-DSV-8-CHECKPOINT-SERVED` **A non-2-bit quantized V4.1 Flash-1017 checkpoint is served** - CRITICAL; An OpenAI-compatible endpoint on this workstation returns completions from a quantized DeepSeek V4.1 Flash-1017 checkpoint at 3 bits or above
  - overridden-by: ACC-DSV-11-SERVED-ANYBIT
  - test: curl /v1/models and /v1/chat/completions; read the checkpoint config
  - test-tags: FUNCTIONAL, MANUAL
  - log: 2026-12-03T10:58:50Z @kj added
  - log: 2026-12-03T17:48:01Z @kj rejected: superseded by ACC-DSV-11-SERVED-ANYBIT - the no-2-bit floor was amended 2026-12-03
- [x] `ACC-DSV-9-SATURATION-CURVE` **Saturation curve records concurrency tok/s and max tok/s** - HIGH; The campaign report records per-request and aggregate tok/s at concurrency 1, 2, 4, 8, 16 and 32, and the maximum aggregate tok/s
  - evidence: logs/ista225-sat.csv and 09-ista225-2026-12-03.md: per-request mean 27.3,19.9,14.1,5.9,5.1,3.4 and aggregate max 27.8,46.0,57.5,55.4,83.3,109.8 tok/s at levels 1,2,4,8,16,32; maximum 109.8 at 32
  - test: read reports/research/deepseek-v41/09-ista225-2026-12-03.md and logs/ista225-sat.csv
  - test-tags: FUNCTIONAL
  - log: 2026-12-03T10:58:50Z @kj added
  - log: 2026-12-03T21:43:31Z @kj closed: checked the concurrency sweep and CSV
  - log: 2026-12-04T01:34:34Z @kj edited test "read reports/research/deepseek-v41/05-saturation-2026-12-03.md and its CSV" -> "read reports/research/deepseek-v41/09-ista225-2026-12-03.md and logs/ista225-sat.csv"
- [x] `ACC-DSV-10-HARDWARE-RECIPE` **Best recipe for this workstation is written** - HIGH; A recipe in the my-gpu skill serves the checkpoint with the exact engine, flags and measured numbers for this workstation
  - evidence: r15-deepseek-v4-flash-ista225.md Serve section holds the exact llama-server command with -t 16, --n-cpu-moe 20 and no --ple; measured tables give 30.51 max / 25.53 mean single stream and 109.8 tok/s at 32 requests; the 109.8 aggregate is labelled default-32-threads, not -t 16
  - test: read docs/recipes/models/deepseek-v41-flash-1017.md (old id r15)
  - test-tags: MANUAL
  - log: 2026-12-03T10:58:50Z @kj added
  - log: 2026-12-03T21:43:32Z @kj closed: read recipe r15
  - log: 2026-12-03T22:43:24Z @kj edited evidence "r15-deepseek-v4-flash-ista225.md Serve section holds the exact llama-server command with -t 16, --n-cpu-moe 20 and no --ple; measured tables give 30.51 max / 25.53 mean single stream and 109.8 tok/s at 32 requests" -> "r15-deepseek-v4-flash-ista225.md Serve section holds the exact llama-server command with -t 16, --n-cpu-moe 20 and no --ple; measured tables give 30.51 max / 25.53 mean single stream and 109.8 tok/s at 32 requests; the 109.8 aggregate is labelled default-32-threads, not -t 16"
  - log: 2026-12-06T23:53:29Z @cc edited test "read .claude/skills/my-gpu/references/recipes/r15-*.md" -> "read docs/recipes/models/deepseek-v41-flash-1017.md (old id r15)"
  - log: 2026-12-06T23:53:57Z @cc path updated to the per-model layout; old-id map at docs/recipes/README.md:33-52
- [x] `ACC-DSV-11-SERVED-ANYBIT` **A quantized V4.1 Flash-1017 checkpoint is served** - CRITICAL; An OpenAI-compatible endpoint on this workstation returns completions from a quantized DeepSeek V4.1 Flash-1017 checkpoint, whatever its bit width
  - evidence: /v1/chat/completions (bench_saturation.py) returned completions from the ISTA IQ2_XS checkpoint served as deepseek-v41-flash; probes answered 4 and 2468 (09-ista225-2026-12-03.md Correctness; probe.md)
  - overrides: ACC-DSV-8-CHECKPOINT-SERVED
  - test: curl /v1/models and /v1/chat/completions; read the checkpoint config
  - test-tags: FUNCTIONAL, MANUAL
  - mechanism: 2026-12-04T01:34:34Z @kj llama.cpp serves the ISTA-DASLab IQ2_XS 2.25 bpw set with the IQ4_NL Engram as shard 6 (no --ple), -t 16; the UD-Q4_K_XL serve it replaced is described in the older record below
  - mechanism: 2026-12-03T17:48:01Z @kj llama.cpp serves the UD-Q4_K_XL GGUF with the Q6_K Engram via --ple; any released build, 2-bit included, may replace it after a measured trial per the 2026-12-03 amendment
  - log: 2026-12-03T17:48:01Z @kj added
  - log: 2026-12-03T21:43:32Z @kj closed: recorded the measured 2.25 bpw trial
  - log: 2026-12-04T01:34:34Z @kj mechanism overridden; reason: the mechanism changed to the ISTA serve after the measured trial
- [x] `ACC-DSV-12-XXS-MEASURED` **The IQ2_XXS 2.00 bpw build is measured against the 2.25 build** - HIGH; The IQ2_XXS 2.00 bpw backbone, served with the shared IQ4_NL Engram in llama.cpp, answers the correctness probes and records single-stream and concurrency throughput in a dated report with the 2.00-versus-2.25 comparison
  - evidence: Report 10-ista200-2026-12-04.md and logs/ista200-sat*.csv: the 2.00 build at ncm 15 beats 2.25 on every throughput point - 32.7 mean single stream at 512 tokens, 115.9 aggregate at 256 - at 90,146 MiB VRAM; E31-H114 partially confirmed.
  - test: read reports/research/deepseek-v41/10-ista200-2026-12-04.md, logs/ista200-l1-*.csv and logs/ista200-sat.csv; check hypothesis E31-H114's verdict
  - test-tags: FUNCTIONAL, MANUAL
  - mechanism: 2026-12-04T03:46:28Z @kj serve at --n-cpu-moe 15 (fallbacks 20 and 12), probes 4 and 2468, bench levels 1 and 1..32 at 128 and 256 tokens, then verdict E31-H114 against the pre-registered 1.08-1.15x band
  - log: 2026-12-04T03:46:28Z @kj added
  - log: 2026-12-04T04:57:42Z @kj closed
- [x] `ACC-DSV-13-DSPARK-EVALUATED` **DSpark draft model evaluated on both builds** - HIGH; Both the 2.00 and the 2.25 builds are measured with the DSpark draft model, ungated and with the 0.75 confidence gate, and the best recipe states whether speculation pays and at what VRAM cost
  - evidence: Reports 21-dspark-2026-12-04.md and 22-dspark225-2026-12-04.md with E31-H116 and H117 both refuted: the drafter added at most 5 percent single stream and cost 17-37 percent aggregate on both builds; the recipe serves without it.
  - test: read reports 21-dspark-2026-12-04.md and 22-dspark225-2026-12-04.md and the E31-H116 and H117 verdicts
  - test-tags: MANUAL
  - mechanism: 2026-12-04T05:18:15Z @kj the drafter proposes up to three tokens per step and an accepted token costs no target forward; the Q8_0 drafter is 7,607 MiB, which fits the 2.25 build's 17 GB headroom comfortably and the 2.00 build's 7.7 GB only at the edge
  - log: 2026-12-04T05:18:15Z @kj added
  - log: 2026-12-04T06:59:25Z @kj closed
- [x] `ACC-DSV-14-ALTERNATIVES-TRIED` **Every runnable alternative engine is tried before the recipe is final** - HIGH; The latest llama.cpp release, ik_llama.cpp, NInfer and vLLM with EXL3 TP2 are each measured on this rig under the 512-token protocol, on the 2.00 and 2.25 sets where the engine reads them, or recorded as blocked with the reason
  - evidence: llama.cpp v1.1.1 and c1d3746, ik_llama.cpp, NInfer and vLLM+EXL3 TP2 each measured under the 512-token protocol or blocked with the reason: E31-H118, H119, H120, H121, H134, H139; reports 23 and 25
  - test: read reports 23-others-2026-12-05.md and 15-exl3-tp2-2026-12-04.md and the E31-H118 to H121 verdicts
  - test-tags: MANUAL
  - mechanism: 2026-12-05T15:05:26Z @kj each engine is served on GPU 1 (or both cards for TP2), probed with 2+2 and 1234*2, measured at 128 tokens single stream and with the 512-token sweep and half-rate rule; an engine that fails to build, load or answer is recorded as blocked
  - log: 2026-12-05T15:05:26Z @kj added
  - log: 2026-12-06T19:26:32Z @kj closed
- [x] `ACC-DSV-15-FINAL-RECIPE` **Recipe, research note and campaign page carry the final per-workload choice** - HIGH; Recipe r15, the research note and the campaign page name the measured best configuration for one user and for many users, with the 128, 256 and 512-token single-stream numbers, the aggregate and the half-rate concurrency of each
  - evidence: Reports 25-28; revised research note references/[research] DeepSeek V4.1 Flash.md; campaign page tmp/artefacts/deepseek-v41-campaign.html; exported my-gpu skill (14 chooser lines, 5 checks pass): K1 114.05, 256 readings 111.84/80.61/60.97, context results, Qwen 60/60 tie.
  - test: read docs/recipes/models/deepseek-v41-flash-1017.md, the research note and tmp/artefacts/deepseek-v41-campaign.html
  - test-tags: MANUAL
  - mechanism: 2026-12-05T15:05:26Z @kj the documents are rewritten from the measured reports 10, 19, 20, 21, 22 and 23 after the alternative-engine trials finish
  - log: 2026-12-05T15:05:26Z @kj added
  - log: 2026-12-05T19:32:32Z @kj 2026-12-05 direction: a recipe for every measured build and engine; the winner named per workload by working comfort - single user by the 512-token single-stream mean against a 100 tok/s target, multi-agent by steady per-request speed (per-request mean at 4 and 8 requests, mean first-token wait at 8, aggregate at 32); quality from publisher figures; 1-bit builds recorded, not recommended; reason: records the Star Colonel's direction in full
  - log: 2026-12-06T23:29:33Z @kj closed
  - log: 2026-12-06T23:53:29Z @cc edited test "read .claude/skills/my-gpu/references/recipes/r15-*.md, the research note and tmp/artefacts/deepseek-v41-campaign.html" -> "read docs/recipes/models/deepseek-v41-flash-1017.md, the research note and tmp/artefacts/deepseek-v41-campaign.html"
  - log: 2026-12-06T23:53:57Z @cc path updated to the per-model layout; old-id map at docs/recipes/README.md:33-52
- [x] `ACC-DSV-16-HALFRATE-LENGTH` **Half-rate concurrency stated per output length** - HIGH; Every measured stack states its nominal single-stream rate and its half-rate concurrency at 256 and at 512 output tokens, extended past 32 requests when 32 has not halved the rate
  - evidence: Report 19-sat512-2026-12-04.md: one card 27.28/25.33 nominal at 256/512 with half-rate 4/2, pair 41.68/35.74 with 2/4, Strata 50.83/54.01 with 4/4; level 8 is below half everywhere, so no extension was needed
  - test: read reports/research/deepseek-v41/19-sat512-2026-12-04.md and the 512-token CSVs under logs/
  - test-tags: MANUAL
  - mechanism: 2026-12-05T15:05:30Z @kj the level-1 per-request mean is the nominal; the half-rate point is the largest level whose per-request mean is still at or above half of it; if level 32 is still above half the server restarts with -np 64 and levels 32, 64 and 128 run
  - log: 2026-12-05T15:05:30Z @kj added
  - log: 2026-12-05T15:05:30Z @kj closed
- [x] `ACC-DSV-17-MAX-PERF` **Drafters and tuning levers screened for maximum performance on the 1.75 and 2.00 builds** - HIGH; For the 1.75 build (NInfer) and the 2.00 build (Strata, NInfer, llama.cpp), every available drafter and tuning lever is screened with both probes and level 1 at 128 and 512 tokens; the best single-user and the best multi-agent configuration per build run the 512-token saturation sweep; the results are in the hypothesis ledger and a dated report in reports/research/deepseek-v41/
  - evidence: report 25 25-maxperf-2026-12-06.md (231 lines, verifier FIXED 11); E31-H122..H141 recorded in the ledger: 7 Confirmed, 5 Refuted, 4 Partial, 3 Blocked, 1 Dropped
  - test: read the screen and sweep CSVs logs/comfort-<ID>-l1-128.csv, logs/comfort-<ID>-l1-512.csv, logs/comfort-<ID>-l48.csv and logs/comfort-<ID>-sat512.csv (trials T1-T19 and sweeps S1-S4 of tmp/workflows/deepseek-v41-comfort/trials.md), reports/research/deepseek-v41/*-maxperf-2026-12-*.md and the E31 verdicts of these trials in docs/experiments/quantized-inference-experiments.md
  - test-tags: FUNCTIONAL, MANUAL
  - log: 2026-12-05T19:32:38Z @kj added; reason: names both builds, the four engine pairings and the screen and sweep protocol
  - log: 2026-12-05T19:57:58Z @kj edited test "read the screen and sweep CSVs logs/max175-*.csv and logs/max200-*.csv (level 1 at 128 and 512 tokens, 512-token saturation), reports/research/deepseek-v41/*-maxperf-2026-12-*.md and the E31 verdicts of these trials in docs/experiments/quantized-inference-experiments.md" -> "read the screen and sweep CSVs logs/comfort-<ID>-l1-128.csv, logs/comfort-<ID>-l1-512.csv, logs/comfort-<ID>-l48.csv and logs/comfort-<ID>-sat512.csv (trials T1-T19 and sweeps S1-S4 of tmp/workflows/deepseek-v41-comfort/trials.md), reports/research/deepseek-v41/*-maxperf-2026-12-*.md and the E31 verdicts of these trials in docs/experiments/quantized-inference-experiments.md"; reason: the test named logs/max175-*.csv and logs/max200-*.csv, which the trial plan does not write; the plan writes logs/comfort-<ID>-*.csv
  - log: 2026-12-05T21:03:29Z @kj scope of this round. Screened: every trial of tmp/workflows/deepseek-v41-comfort/trials.md (T1-T19, C0), a Strata one-card control, the Strata tuner (--tune quick, then thorough), DSpark off, --speed faster (measured, marked as changing answers), a NInfer control, NInfer --draft-tokens 1, 2 and 4, --draft-experts 32 and --lookup-ngram; registered as E31-H122 to E31-H138 (E31-H124 dropped: Strata already decodes one conversation at a time by default). Excluded: the llama.cpp drafter variations (--spec-draft-n-max 1/2/4/5, --spec-draft-n-min, p-min, probabilistic sampling, -np 1, the drafter on v1.1.1, --spec-type ngram-*), because llama.cpp's single stream on the 2.00 set is 32.7 tok/s and DSpark at n-max 3 added 5 percent to it while costing 20-37 percent of the aggregate (reports 21, 22), so no variation reaches Strata's 59.2 tok/s or keeps llama.cpp's many-user lead; one DSpark trial on the pair (T19, E31-H138) checks the case with every expert in VRAM. NInfer --ngram-residency, because the 103 GiB Engram table is read through the page cache, which the 503 GiB host keeps warm; the CPU share levers (--expert-dma-share, --expert-cpu-threads), because with a large expert cache few experts miss and expert parallelism refuses the CPU share (lever inventory of the same trials.md); reason: fixes the lever set this round screens and the levers it leaves out, so the screen is judged against a stated scope
  - log: 2026-12-06T19:26:32Z @kj closed
- [x] `ACC-DSV-26-BIT-QUALITY` **The 1-bit build's quality is measured before it is recommended or ruled out** - HIGH; The WaveCut IQ1_M NInfer build and the ISTA 2.00 build answer a fixed exact-answer question set; the hosted DeepSeek API is the full-precision reference. The accuracy drop decides the recommendation; bit width alone never rules a build out.
  - evidence: report 27 (verified PASS 46 numbers): WaveCut IQ1_M, ISTA 2.00 converted and Coder IQ2_XXS each 60/60 on the fixed exact-answer set against the hosted 60/60; measured drop 0.0 points; the recommendation follows that measurement, not bit width
  - test: Run the fixed set against the hosted API, NInfer IQ1_M and Strata 2.00; score exact answers and report the drop
  - test-tags: FUNCTIONAL, MANUAL
  - log: 2026-12-06T14:02:00Z @kj added
  - log: 2026-12-06T20:08:20Z @kj closed
- [x] `ACC-DSV-27-MODEL-CHOICE` **DeepSeek V4.1 Flash stays the served model while it beats Qwen3.8-Flash-Next and Qwen 4 at satisfactory speed** - HIGH; The DeepSeek build at the quantization actually served is compared with Qwen3.8-Flash-Next and Qwen 4 at their served quantization, on the same fixed quality set and speed tests. Full-precision scores are context only. DeepSeek stays the default only while it leads at satisfactory tok/s. When the fixed local quality set ties, the public full-precision lead decides (Star Colonel, 2026-12-07).
  - evidence: Report 28: fixed 60-item set ties 60/60, Qwen3.8-Flash-Next and every served DeepSeek build; public full-precision lead decides: DeepSeek AA Intelligence Index v5.0.2 32 vs 28, LiveBench Overall 81.11 vs 76.19; served Coder IQ2_XXS 114.05 tok/s single stream, above the 100 tok/s floor (report 25)
  - test: Compare the public benchmark scores and the measured on-rig speeds; apply the Star Colonel's satisfactory tok/s threshold
  - test-tags: MANUAL
  - log: 2026-12-06T14:02:35Z @kj added
  - log: 2026-12-06T14:21:52Z @kj amended text "The best served DeepSeek build is compared with Qwen3.8-Flash-Next and Qwen 4 on the public benchmarks the Star Colonel uses, and with their measured speeds on this rig. DeepSeek stays the default only while it leads and its tok/s is satisfactory; otherwise the winner replaces it." -> "The DeepSeek build at the quantization actually served is compared with Qwen3.8-Flash-Next and Qwen 4 at their served quantization, on the same fixed quality set and speed tests. Full-precision scores are context only. DeepSeek stays the default only while it leads at satisfactory tok/s."
  - log: 2026-12-06T22:59:53Z @kj closed
  - log: 2026-12-06T23:53:18Z @cc reopened; evidence retired: Report 28: same-set 60/60 both at served quantization; public scores DeepSeek AA 32 vs Qwen 28, LiveBench 81.11 vs 76.19; Coder 114.05 tok/s at the 100 tok/s floor; Qwen 4 has no distinct checkpoint (Qwen4Exp is Qwen3.8-Flash-Next).; reason: the round-1 review reopens it on its own evidence
  - log: 2026-12-06T23:53:24Z @cc edited evidence added "Report 28: on the same fixed 60-item exact-answer set, Qwen3.8-Flash-Next answers 60/60 and each served DeepSeek build answers 60/60 at the served quantization - a tie at the set's 100 percent ceiling, no measured lead in either direction (report 28:75,78,82). The public full-precision averages, AA Intelligence Index v5.0.2 32 vs 28 and LiveBench Overall 81.11 vs 76.19, are context only under this criterion's amended text. The 1.75-bit WaveCut IQ1_M build measures 85.50 tok/s at the 512-token level-1 protocol, below the Star Colonel's 100 tok/s floor; the served WaveCut Coder IQ2_XXS build measures 114.05, above it (report 25). Qwen's 187.1 tok/s is a 100-token median on the pinned v0.1.44.1 install, not a 512-token reading, so the speed comparison is not like-for-like (report 28:68-70,89-90). Qwen 4: no distinct checkpoint in the saved data; a separate Qwen 4 release is unmeasured (reports/research/public-benchmarks/model-choice-2026-12-06.md:11,315-316)."; reason: the round-1 review requires the criterion evidence to state the tie with its sources in full
  - log: 2026-12-06T23:53:26Z @cc reopened: the lead limb this criterion requires is not established by the 60/60 tie, and E31-H143's recorded verdict says ACC-DSV-27 stays open. The served model remains DeepSeek under docs/model-benchmarking-plan.md:71 (the challenger must lead to replace). The next comparison needs a quality set with headroom and a Qwen 512-token level-1 run.; reason: records why the criterion reopens and what the next comparison needs
  - log: 2026-12-07T14:38:25Z @kj amended text "The DeepSeek build at the quantization actually served is compared with Qwen3.8-Flash-Next and Qwen 4 at their served quantization, on the same fixed quality set and speed tests. Full-precision scores are context only. DeepSeek stays the default only while it leads at satisfactory tok/s." -> "The DeepSeek build at the quantization actually served is compared with Qwen3.8-Flash-Next and Qwen 4 at their served quantization, on the same fixed quality set and speed tests. Full-precision scores are context only. DeepSeek stays the default only while it leads at satisfactory tok/s. When the fixed local quality set ties, the public full-precision lead decides (Star Colonel, 2026-12-07)."; reason: the existing criterion text is kept whole and the Star Colonel's 2026-12-07 tie rule is appended
  - log: 2026-12-07T14:38:29Z @kj closed: closed on the Star Colonel's 2026-12-07 tie rule: the 60/60 tie goes to the public full-precision lead; DeepSeek V4.1 Flash stays the served model
- [x] `ACC-DSV-28-SINGLE-STREAM` **The served DeepSeek build reaches a satisfactory single-user single-stream speed** - HIGH; One user, one request at a time, 512-token stream: the served build's level-1 mean is measured on one and two cards and reported against the 100 tok/s comfort target. The Star Colonel sets the acceptable floor.
  - evidence: Star Colonel set the floor at 100 tok/s on 2026-12-06; one card: Coder IQ2_XXS measured 114.05 tok/s at 512 (max 115.43, report 25), above it; best unpruned build 85.50 below it, recorded; two cards: Strata best 67.20; Coder IQ2_XXS retry 2026-12-07 refused at engine start in both layouts, no weights loaded (tmp/workflows/decisions/twocard.md); NInfer host-expert layout blocked (E31-H136)
  - test: Run bench_saturation at level 1, 512 tokens, three rounds, on one and two cards; report the mean
  - test-tags: FUNCTIONAL
  - log: 2026-12-06T14:30:29Z @kj added
  - log: 2026-12-06T20:09:47Z @kj closed
  - log: 2026-12-07T14:38:34Z @kj edited evidence "Star Colonel set the floor at 100 tok/s on 2026-12-06; Coder IQ2_XXS measured 114.05 tok/s at 512 on one card (max 115.43, report 25), above it; best unpruned build 85.50 below it, recorded; two-card best Strata 67.20; NInfer two-card blocked (E31-H136)" -> "Star Colonel set the floor at 100 tok/s on 2026-12-06; one card: Coder IQ2_XXS measured 114.05 tok/s at 512 (max 115.43, report 25), above it; best unpruned build 85.50 below it, recorded; two cards: Strata best 67.20; Coder IQ2_XXS retry 2026-12-07 refused at engine start in both layouts, no weights loaded (tmp/workflows/decisions/twocard.md); NInfer host-expert layout blocked (E31-H136)"; reason: the evidence now names the one-card and the two-card results, including the 2026-12-07 Coder two-card retry
  - log: 2026-12-07T14:38:34Z @kj two-card retry of the served Coder IQ2_XXS (Star Colonel decision 2026-12-07): ninfer-serve 2026-12-03.2 refused --devices 0,1 with device experts (one device only) and --tensor-parallel with device experts (needs --expert-residency host|disk); stays closed on the one-card 114.05 tok/s

## Recipes `RCP`

The recipe reorganisation: one file per model in docs/recipes/models/ in one template, the shared parts in docs/recipes/shared/, the one cross-model choice doc, and the skill export

- log: 2026-12-06T10:42:53Z @kj category created

- [x] `ACC-RCP-18-MODELS` **One file per model in docs/recipes/models/ in the template's heading order** - CRITICAL; Every model the old recipes and the docs cover has exactly one file in docs/recipes/models/, and each file carries the model template's headings in order.
  - evidence: 14 model files match the plan's 14 paths; every file in the model template heading order (verify.md gate 1, 0 bad)
  - test: Compare docs/recipes/models/ with the model list in tmp/workflows/recipes-per-model/plan.md and diff each file's '## ' heading sequence against docs/recipes/TEMPLATE.md
  - test-tags: MANUAL
  - log: 2026-12-06T10:42:53Z @kj added
  - log: 2026-12-06T11:13:00Z @cc closed
- [x] `ACC-RCP-19-SHARED` **The four shared parts in docs/recipes/shared/ in the shared template** - HIGH; toolchain-env.md, llamacpp-build.md, claude-code-launcher.md and speculative-decoding.md live in docs/recipes/shared/, each in the shared template's heading order and naming the model recipes that use it.
  - evidence: 4 shared files in the shared template heading order, each naming the model recipes that use it (verify.md gate 1, 0 bad)
  - test: List docs/recipes/shared/ and diff each file's '## ' heading sequence against the shared template in docs/recipes/TEMPLATE.md
  - test-tags: MANUAL
  - log: 2026-12-06T10:42:57Z @kj added
  - log: 2026-12-06T11:13:00Z @cc closed
- [x] `ACC-RCP-20-NUMBERS` **No measured number of the old recipes lost** - CRITICAL; Every measured number and every verbatim serve command in the snapshot copies under tmp/workflows/recipes-per-model/before/ appears in the new docs/recipes/ files, except a number superseded by a later measurement of the same setup, listed as dropped with its reason.
  - evidence: Every numeric token of the 30 before r0-r15 copies carried except 262k=262,144 and 4,700=4,700.0; every command carried; dropped measurements: none (verify.md gate 2)
  - test: Extract the numbers and code blocks of each before copy and check each against the new recipe files it maps to
  - test-tags: MANUAL
  - log: 2026-12-06T10:42:57Z @kj added
  - log: 2026-12-06T11:13:01Z @cc closed
- [x] `ACC-RCP-21-SOTA` **The SOTA doc helps choose a model and keeps the benchmarks and performance results, each number equal to its recipe's** - HIGH; docs/quantized-inference-sota.md has a chooser of job to model to winning setup to headline numbers to recipe link, keeps every benchmark and performance table with its recipe named, and every number equals the recipe's value.
  - evidence: 24-row chooser plus DeepSeek E31/comfort/publisher tables and Qwen3.8 paragraph equal the recipes; only derived shares 163%/33%, 8 of 8 equal round(mean); fixed 96,910, 22.6/20.9/2.1, 189 counts, Qwen3.8 exact values (verify.md gate 3)
  - test: Compare every number in the SOTA chooser, benchmark and performance tables with the recipe file it cites
  - test-tags: MANUAL
  - log: 2026-12-06T10:42:57Z @kj added
  - log: 2026-12-06T11:13:01Z @cc closed
- [x] `ACC-RCP-22-RULES` **The recipe rules written in .claude/CLAUDE.md, docs/recipes/README.md and the export-as-skill command** - HIGH; All three carry the five rules: a recipe is the state of the art for one model on this rig, one file per model in the template, experiments run against the current recipe as control, the SOTA doc is the one cross-model document, and recipes are edited only in docs/recipes/.
  - evidence: The five rules are in .claude/CLAUDE.md, docs/recipes/README.md and, after the added Rules bullet, .claude/commands/export-as-skill.md (verify.md gate 3 and criterion 22)
  - test: Grep .claude/CLAUDE.md, docs/recipes/README.md and .claude/commands/export-as-skill.md for each of the five rules
  - test-tags: MANUAL
  - log: 2026-12-06T10:42:58Z @kj added
  - log: 2026-12-06T11:13:01Z @cc closed
- [x] `ACC-RCP-23-SKILL-COPY` **The skill's references/recipes/ is an exact copy of docs/recipes/ and the home skill equals the project skill** - HIGH; The my-gpu skill's references/recipes/ holds an exact copy of docs/recipes/ (README.md, TEMPLATE.md, models/, shared/), and the global ~/.claude/skills/my-gpu is equal to the project skill.
  - evidence: diff -rq --exclude=.ipynb_checkpoints docs/recipes .claude/skills/my-gpu/references/recipes empty; diff -rq .claude/skills/my-gpu ~/.claude/skills/my-gpu empty (verify.md gate 5)
  - test: diff -r docs/recipes .claude/skills/my-gpu/references/recipes and diff -r .claude/skills/my-gpu ~/.claude/skills/my-gpu, both empty
  - test-tags: FUNCTIONAL, MANUAL
  - log: 2026-12-06T10:42:58Z @kj added
  - log: 2026-12-06T11:13:01Z @cc closed
- [x] `ACC-RCP-24-LINKS` **No broken relative link in docs/, README.md or .claude/CLAUDE.md; skill copies documented** - MEDIUM; Every relative markdown link in docs/, README.md and .claude/CLAUDE.md resolves to an existing file or directory. The skill's recipes are exact copies of docs/recipes and keep their repository-relative evidence links, which resolve in the repository; the recipes README states this.
  - evidence: tmp/workflows/recipes-links-fix/verify.md PASS 2026-12-06: 323 relative links in docs/, README.md and .claude/CLAUDE.md resolve; skill copies byte-identical (diff -rq empty); README line present in both; criterion amended per the Star Colonel's 2026-12-06 decision
  - test: Resolve every relative link target in those files against the filesystem and report each miss
  - test-tags: FUNCTIONAL
  - log: 2026-12-06T10:42:58Z @kj added
  - log: 2026-12-06T11:13:12Z @cc verify-fail; reason: 78 relative evidence links in the exact skill copies do not resolve inside .claude/skills/my-gpu (reports 52, src 10, tmp 4, logs 3, experiments 2, notebooks 2, defects 2, old recipe ids 2, references 1); all resolve at their docs/ source; exactness (ACC-RCP-23) forbids rewriting; policy decision needed
  - log: 2026-12-06T11:16:27Z @kj amended title "No broken relative link in docs/, README.md, .claude/CLAUDE.md or the skill" -> "No broken relative link in docs/, README.md or .claude/CLAUDE.md; skill copies documented"; text "Every relative markdown link in docs/, README.md, .claude/CLAUDE.md, the project skill and the home skill resolves to an existing file or directory." -> "Every relative markdown link in docs/, README.md and .claude/CLAUDE.md resolves to an existing file or directory. The skill's recipes are exact copies of docs/recipes and keep their repository-relative evidence links, which resolve in the repository; the recipes README states this."
  - log: 2026-12-06T11:20:15Z @kj closed
- [x] `ACC-RCP-25-RECORD` **The record workflow writes DeepSeek results into the DeepSeek recipe and then the SOTA doc** - MEDIUM; tmp/workflows/deepseek-v41-record.js tells its SOTA stage to update docs/recipes/models/deepseek-v41-flash-1017.md first (Pick, the Setup sections, Tested no gain, Under test, Not measured or blocked) and then copy the changed numbers into the SOTA chooser and performance tables.
  - evidence: Step 1 of tmp/workflows/deepseek-v41-record.js writes docs/recipes/models/deepseek-v41-flash-1017.md first, Step 2 copies into the SOTA doc; syntax passes under the Workflow async wrapper (verify.md gate 6)
  - test: Read the record workflow's stage instructions, confirm they name the DeepSeek recipe before the SOTA doc, and run node --check on it
  - test-tags: MANUAL
  - log: 2026-12-06T10:42:58Z @kj added
  - log: 2026-12-06T11:13:01Z @cc closed

## GLM-5.3 `GLM`

GLM-5.3-Flash investigation after the DeepSeek V4.1 campaign

- log: 2026-12-06T17:08:54Z @kj category created

- [x] `ACC-GLM-29-FLASH-STUDY` **GLM-5.3-Flash is investigated after DeepSeek V4.1 completes** - MEDIUM; After the DeepSeek V4.1 campaign closes, the GLM-5.3-Flash checkpoints that fit the pair (EXL3 3.05 bpw 116 GiB, unsloth UD-Q3_K_XL 137.4 GiB, Maya-L 145.6 GiB) are tried on this rig. The measured speed and quality against DeepSeek decide the served model.
  - evidence: docs/recipes/models/glm-53-flash.md records the carrier at 81.40 tok/s mean at 512 (128 mean 80.12, 60/60 fixed set) and every other measured setup; docs/experiments/glm-53-flash-experiments.md E01-H1 to E01-H17 carry the campaign; investigation complete under the campaign rule against arms that cannot change the verdict: the unsloth UD-Q3_K_XL candidate was never downloaded or served, predicted 53.9 tok/s central, below the 81.40 carrier; bar not met (DeepSeek V4.1 114.05 against the highest kept 81.40), carrier recorded, served model unchanged
  - test: Run docs/model-benchmarking-plan.md on GLM-5.3-Flash after the DeepSeek criteria close; compare with the DeepSeek numbers
  - test-tags: FUNCTIONAL, MANUAL
  - log: 2026-12-06T17:08:54Z @kj added
  - log: 2026-12-09T12:05:35Z @cc closed: GLM-5.3-Flash screen closed as a measured non-adoption
  - log: 2026-12-09T12:30:45Z @cc edited evidence "docs/recipes/models/glm-53-flash.md records the carrier at 81.40 tok/s mean at 512 (128 mean 80.12, 60/60 fixed set) and every other measured setup; docs/experiments/glm-53-flash-experiments.md E01-H1 to E01-H17 carry the campaign; investigation complete, bar not met (DeepSeek V4.1 114.05 against the best measured 81.40), carrier recorded, served model unchanged" -> "docs/recipes/models/glm-53-flash.md records the carrier at 81.40 tok/s mean at 512 (128 mean 80.12, 60/60 fixed set) and every other measured setup; docs/experiments/glm-53-flash-experiments.md E01-H1 to E01-H17 carry the campaign; investigation complete under the campaign rule against arms that cannot change the verdict: the unsloth UD-Q3_K_XL candidate was never downloaded or served, predicted 53.9 tok/s central, below the 81.40 carrier; bar not met (DeepSeek V4.1 114.05 against the highest kept 81.40), carrier recorded, served model unchanged"; reason: complete the closure evidence: qualify the maximum and record the untried unsloth candidate

## Qwen 4 35B-A3B `QWEN`

The Qwen 4 35B-A3B screening and campaign on this rig

- log: 2026-12-08T10:38:55Z @cc category created

- [x] `ACC-QWEN-30-FIT` **Fit arithmetic and shortlist** - HIGH; before any load, each candidate build's weights, KV at 32k and 262k, activations and 2 GiB headroom are computed against the PRO 6000 and PRO 5000, and two to three builds are shortlisted
  - evidence: shortlist.md fit table: 7 builds with 32k/262k arithmetic against 93.87 GiB PRO 6000 (FP8 41.38/43.63, Q4_K_M 24.61/29.05, Q8_0 39.61/44.05, Q2_K 19.92/24.36, IQ3_XXS 19.17/23.61, BF16 70.01/74.46); decision table marks (a) vLLM FP8 first load, (b) GGUF fallback
  - test: read tmp/workflows/qwen4-scout/shortlist.md; every build has its arithmetic and one is marked first load
  - test-tags: MANUAL
  - mechanism: 2026-12-08T10:38:55Z @cc docs/model-benchmarking-plan.md section 3: fit and placement before any load; never start with one build
  - log: 2026-12-08T10:38:55Z @cc added
  - log: 2026-12-08T14:20:48Z @cc closed
- [x] `ACC-QWEN-31-HYPOTHESES` **New hypothesis pack** - HIGH; the model hypothesis document docs/experiments/qwen4-35b-a3b-experiments.md carries every hypothesis with its lever, prediction and acceptance bar before its first trial, and every trial result and verdict is recorded there through hypothesis-tools
  - evidence: hypothesis-tools list: 11 hypotheses all verdicted - Refuted 4, Confirmed 3, Blocked 3, Lost 1; check OK, no errors, 1 warning (documented Lost label on E01-H11); every block carries Prediction, Acceptance bar, Result and Verdict
  - test: hypothesis-tools list docs/experiments/qwen4-35b-a3b-experiments.md and every Qwen 4 hypothesis has a prediction, an acceptance bar and a verdict
  - test-tags: MANUAL
  - mechanism: 2026-12-08T10:38:55Z @cc the plan's sections 2 and 3 and the experiments log: a new model gets its own round; hypotheses registered before trials
  - log: 2026-12-08T10:38:55Z @cc added
  - log: 2026-12-08T10:49:45Z @cc amended text "the experiments ledger opens a new round for Qwen 4 with every hypothesis carrying its lever, prediction and acceptance bar before its first trial, and every trial's result and verdict is recorded through hypothesis-tools" -> "the model hypothesis document docs/experiments/qwen4-35b-a3b-experiments.md carries every hypothesis with its lever, prediction and acceptance bar before its first trial, and every trial result and verdict is recorded there through hypothesis-tools"; reason: per-model hypothesis document doctrine 2026-12-08
  - log: 2026-12-08T10:49:47Z @cc edited test "hypothesis-tools list docs/experiments/quantized-inference-experiments.md; every Qwen 4 hypothesis has a prediction, an acceptance bar and a verdict" -> "hypothesis-tools list docs/experiments/qwen4-35b-a3b-experiments.md and every Qwen 4 hypothesis has a prediction, an acceptance bar and a verdict"; reason: per-model hypothesis document doctrine 2026-12-08
  - log: 2026-12-08T14:20:48Z @cc closed
- [x] `ACC-QWEN-32-LOADGATE` **Load gate** - HIGH; the first build loads on the PRO 6000 and the record carries the exact launch line, ready time, CUDA free memory before and after, and every refusal verbatim; the readiness poll also watches the server process
  - evidence: loadgate.md:64-74: launch line verbatim, model loaded and listening 16.04 s, /v1/models 14 s later, CUDA 96,126 MiB free before and after, three vLLM CuTe-DSL refusals quoted verbatim; readiness watchdog watched the server process
  - test: read tmp/workflows/qwen4-scout/loadgate.md and compare the launch line with the engine recipe
  - test-tags: FUNCTIONAL, MANUAL
  - mechanism: 2026-12-08T10:38:55Z @cc plan section 3: the load gate names the launch, the ready time and the free memory; a refused startup must not leave the port poll blocked
  - log: 2026-12-08T10:38:55Z @cc added
  - log: 2026-12-08T14:20:48Z @cc closed
- [x] `ACC-QWEN-33-PROBES` **Exact-answer probes** - HIGH; before any measurement, the prompt What is 2+2? answers 4 and the prompt What is 1234*2? answers 2468 at temperature 0
  - evidence: loadgate.md:76-81: 2+2 returned 4 and 1234*2 returned 2468, both finish stop at temperature 0; raw probe-2plus2.json and probe-1234x2.json; the same probes pass in campaign measure.md:31-34, engines and agentic stages
  - test: POST both prompts to /v1/chat/completions and compare the exact answers
  - test-tags: FUNCTIONAL
  - mechanism: 2026-12-08T10:38:55Z @cc plan section 3: the two probes catch a wrong chat template before any measurement
  - log: 2026-12-08T10:38:55Z @cc added
  - log: 2026-12-08T14:20:48Z @cc closed
- [x] `ACC-QWEN-34-READING` **Decisive reading** - HIGH; one level-1 reading at 512 completion tokens, three rounds at temperature 0, with a control repeated in the same batch; the CSV and MD carry the mean and maximum
  - evidence: reading.md: 187.6 mean and 197.5 max wall tok/s at 512; same-session control-reading.md: control 181.65 mean/200.98 max, reading 193.06 mean/195.76 max, +2.91 percent against the screen mean; CSVs logs/qwen4-samebatch-{control,reading}-l1-512.csv
  - test: read logs/qwen4-*-l1-512.csv and recompute the mean and maximum
  - test-tags: MANUAL
  - mechanism: 2026-12-08T10:38:55Z @cc plan section 3: one decisive reading, read against a control repeated at the start of its batch
  - log: 2026-12-08T10:38:55Z @cc added
  - log: 2026-12-08T14:20:48Z @cc closed
- [x] `ACC-QWEN-35-LEVERS` **Lever sweep** - MEDIUM; CUDA graphs, draft depth, all draft experts on the GPU, cache size, lanes and card placement are tried in that order on the winner only, and the sweep stops at the first loss
  - evidence: sweep.md and verify.md: control 184.62 (179.93/187.23); CUDA graphs off 68.26 (63.34/77.19), 63.0 percent below and under the 180.93 keep line; sweep stopped at the first lever; five later levers listed not tried
  - test: read the trial records; check the order and that the first losing lever ends the sweep
  - test-tags: MANUAL
  - mechanism: 2026-12-08T10:38:55Z @cc plan section 3: levers in order, stop at the first loss, sweep only the winner
  - log: 2026-12-08T10:38:55Z @cc added
  - log: 2026-12-08T14:20:48Z @cc closed
- [x] `ACC-QWEN-36-PERF` **Performance protocol** - HIGH; single stream at 128 and 512 tokens and saturation at levels 1, 2, 4, 8, 16 and 32 are measured, with the per-request mean, the aggregate and the half-rate point reported
  - evidence: measure.md:48-59 and logs/qwen4-q4km-sat512.csv: levels 1/2/4/8/16/32 mean aggregate 202.9/211.7/214.4/205.3/199.3/193.3, per-request 202.9 down to 24.1, 0 failed; half-rate 4 lanes under the tested-level rule, interpolated crossing 4.94 lanes, first level at or below half is 8
  - test: read the bench CSVs; check every level present and the half-rate point computed
  - test-tags: MANUAL
  - mechanism: 2026-12-08T10:38:55Z @cc plan section 5: bench_saturation.py, fixed prompt, temperature 0, three rounds, CSV and MD always
  - log: 2026-12-08T10:38:55Z @cc added
  - log: 2026-12-08T14:20:48Z @cc closed
  - log: 2026-12-08T15:11:25Z @cc edited evidence "measure.md:48-59 and logs/qwen4-q4km-sat512.csv: levels 1/2/4/8/16/32 mean aggregate 202.9/211.7/214.4/205.3/199.3/193.3, per-request 202.9 down to 24.1, 0 failed; half-rate 4.9 lanes, first level at or below half is 8" -> "measure.md:48-59 and logs/qwen4-q4km-sat512.csv: levels 1/2/4/8/16/32 mean aggregate 202.9/211.7/214.4/205.3/199.3/193.3, per-request 202.9 down to 24.1, 0 failed; half-rate 4 lanes under the tested-level rule, interpolated crossing 4.94 lanes, first level at or below half is 8"
- [x] `ACC-QWEN-37-QUALITY` **Fixed 60-item set** - HIGH; the served build answers the fixed 60-item exact-answer set and the score is recorded against the reference with the ceiling caveat; no recommendation rests on speed or bit width alone
  - evidence: measure.md:63-76 and logs/qwen4-q4km-quality.csv: 60/60 exact match (arithmetic 24/24, code 12/12, conversion 12/12, fact 12/12), 0 failed; all 60 raw answers equal the expected strings; items q01-q60 in tmp/workflows/deepseek-v41-quality/items.jsonl
  - test: run the fixed 60-item set against the server and score by exact match
  - test-tags: FUNCTIONAL, MANUAL
  - mechanism: 2026-12-08T10:38:56Z @cc plan section 6: public scores first, then the fixed set against the reference; bit width alone never rules a build out
  - log: 2026-12-08T10:38:56Z @cc added
  - log: 2026-12-08T14:20:48Z @cc closed
- [x] `ACC-QWEN-38-AGENTIC` **Agentic pass rate** - HIGH; the jupyterlab-hello-anim task runs under the DeepSeek Harness on the Qwen 4 build and the pass rate is recorded against DeepSeek 8/8 on the same task, with the harness named
  - evidence: run.md and verify.md: 8 runs under DeepSeek Harness 0.1.5-rc.1, rewards 1/0/1/0/1/1/1/0 = 5 of 8 for Qwen 4 at a 32,768-token context against 8 of 8 for the WaveCut IQ1_M 1.75 build at a 262,144-token context, a gap measured across windows and not like for like; 0 infrastructure failures; runs.jsonl carries per-run reward, checks, dsh exit and goal phase
  - test: run qbench_agent.py --agent dsh against the server and count reward-1 runs
  - test-tags: MANUAL
  - mechanism: 2026-12-08T22:06:09Z @cc plan section 8: the same task set and scaffold on both models; name the harness with every number
  - log: 2026-12-08T10:38:56Z @cc added
  - log: 2026-12-08T14:20:48Z @cc closed
  - log: 2026-12-08T15:27:16Z @cc edited evidence "run.md and verify.md: 8 runs under DeepSeek Harness 0.1.5-rc.1, rewards 1/0/1/0/1/1/1/0 = 5 of 8 against DeepSeek 8 of 8; 0 infrastructure failures; runs.jsonl carries per-run reward, checks, dsh exit and goal phase" -> "run.md and verify.md: 8 runs under DeepSeek Harness 0.1.5-rc.1, rewards 1/0/1/0/1/1/1/0 = 5 of 8 for Qwen 4 at a 32,768-token context against 8 of 8 for the WaveCut IQ1_M 1.75 build at a 262,144-token context, a gap measured across windows and not like for like; 0 infrastructure failures; runs.jsonl carries per-run reward, checks, dsh exit and goal phase"; reason: residual review F1: name both context windows at the comparison site
  - log: 2026-12-08T22:06:09Z @cc mechanism updated "2026-12-08T10:38:56Z @cc plan section 7: the same task set and scaffold on both models; name the harness with every number" -> "plan section 8: the same task set and scaffold on both models; name the harness with every number"
- [x] `ACC-QWEN-39-RECORDS` **Recipe and SOTA records** - HIGH; docs/recipes/models/qwen4-35b-a3b.md follows TEMPLATE with every setup and its status, and docs/quantized-inference-sota.md carries the same Qwen 4 numbers in its chooser and tables
  - evidence: docs/recipes/models/qwen4-35b-a3b.md follows TEMPLATE with Setups 1-3 and the tested and blocked tables; docs/quantized-inference-sota.md:38,148-159 carry the same 187.6/197.5, 162.4, 193.3, 60/60, 5 of 8; skill references/recipes equals docs/recipes (diff empty)
  - test: diff the skill references against docs/recipes/ and compare the SOTA numbers with the recipe
  - test-tags: MANUAL
  - mechanism: 2026-12-08T22:06:11Z @cc plan section 9: recipe and SOTA carry every number from the same runs
  - log: 2026-12-08T10:38:56Z @cc added
  - log: 2026-12-08T14:20:48Z @cc closed
  - log: 2026-12-08T22:06:11Z @cc mechanism updated "2026-12-08T10:38:56Z @cc plan section 8: recipe and SOTA carry every number from the same runs" -> "plan section 9: recipe and SOTA carry every number from the same runs"
- [x] `ACC-QWEN-40-REPORT` **Report and verifier** - HIGH; one numbered report carries Scope, Protocol, Results, Half-rate point and Limitations, and an independent verifier traces every number to a CSV or a checkpoint and passes
  - evidence: tmp/workflows/qwen4-records/verify.md PASS: all recipe, report and SOTA Qwen numbers trace to checkpoints and CSVs; 189 saturation rows 0 failed, 60/60, 5 of 8 agentic, ik 65.26 and 58/60, levers 184.62 and 68.26; report sections complete; skill copies equal; links check; make test recorded (no .venv, exit 127)
  - test: read the report and the verify checkpoint; trace three numbers to their CSVs
  - test-tags: MANUAL
  - mechanism: 2026-12-08T22:06:12Z @cc plan section 9: one numbered report and an independent verifier that traces every number
  - log: 2026-12-08T10:38:56Z @cc added
  - log: 2026-12-08T14:28:36Z @cc closed
  - log: 2026-12-08T22:06:12Z @cc mechanism updated "2026-12-08T10:38:56Z @cc plan section 8: one numbered report and an independent verifier that traces every number" -> "plan section 9: one numbered report and an independent verifier that traces every number"
- [x] `ACC-QWEN-41-DECISION` **Served-model decision** - CRITICAL; the Qwen 4 build is compared with the served DeepSeek V4.1 build on the fixed quality set and the speed tests, and the served model is chosen under ACC-DSV-27's rule, the decision recorded with its evidence
  - evidence: report 30 Decision and SOTA Decision 2026-12-08: fixed set ties 60/60; ACC-DSV-27-MODEL-CHOICE tie-break to the public full-precision lead, DeepSeek AA 32 and LiveBench 81.11 against no Qwen 4 public figure; agentic 8/8 for the WaveCut IQ1_M 1.75 build at a 262,144-token context against 5/8 for Qwen 4 at a 32,768-token context, a gap measured across windows and not like for like; Qwen faster 187.6 against 114.05; DeepSeek V4.1 Flash-1017 stays served
  - related: ACC-DSV-27-MODEL-CHOICE
  - test: read the report decision section and ACC-DSV-27 log; check the chosen model matches the evidence
  - test-tags: MANUAL
  - mechanism: 2026-12-08T10:38:56Z @cc ACC-DSV-27: served quantization, same fixed quality set and speed tests; a tie is broken by the public full-precision scores
  - log: 2026-12-08T10:38:56Z @cc added
  - log: 2026-12-08T14:20:49Z @cc closed
  - log: 2026-12-08T14:21:03Z @cc edited evidence "report 30 Decision and SOTA Decision 2026-12-08: fixed set ties 60/60; ACC-DSV-27 tie-break to the public full-precision lead, DeepSeek AA 32 and LiveBench 81.11 against no Qwen 4 public figure; agentic 8/8 against 5/8; Qwen faster 187.6 against 114.05; DeepSeek V4.1 Flash-1017 stays served" -> "report 30 Decision and SOTA Decision 2026-12-08: fixed set ties 60/60; ACC-DSV-27-MODEL-CHOICE tie-break to the public full-precision lead, DeepSeek AA 32 and LiveBench 81.11 against no Qwen 4 public figure; agentic 8/8 against 5/8; Qwen faster 187.6 against 114.05; DeepSeek V4.1 Flash-1017 stays served"
  - log: 2026-12-08T15:11:29Z @cc edited evidence "report 30 Decision and SOTA Decision 2026-12-08: fixed set ties 60/60; ACC-DSV-27-MODEL-CHOICE tie-break to the public full-precision lead, DeepSeek AA 32 and LiveBench 81.11 against no Qwen 4 public figure; agentic 8/8 against 5/8; Qwen faster 187.6 against 114.05; DeepSeek V4.1 Flash-1017 stays served" -> "report 30 Decision and SOTA Decision 2026-12-08: fixed set ties 60/60; ACC-DSV-27-MODEL-CHOICE tie-break to the public full-precision lead, DeepSeek AA 32 and LiveBench 81.11 against no Qwen 4 public figure; agentic 8/8 for the WaveCut IQ1_M 1.75 build at a 262,144-token context against 5/8 for Qwen 4 at a 32,768-token context, a gap measured across windows and not like for like; Qwen faster 187.6 against 114.05; DeepSeek V4.1 Flash-1017 stays served"; reason: state the agentic control artifact and window; the gap is measured across windows, not like for like

## Probe ladder post-inference and harness `LADR`

The generic plan's post-inference post-processing step and the harness setup it prescribes

- log: 2026-12-08T21:18:36Z @cc category created

- [x] `ACC-LADR-42-STEP` **Numbered step** - HIGH; the generic plan has a numbered post-inference post-processing step after the performance protocol and before the decision and records step
  - evidence: read the section list: section 7 Post-inference post-processing and harness setup sits between section 5 Performance protocol and section 9 Decision and records; old sections 7-10 became 8-11 and no stale in-file numbering reference remains
  - test: read the section list of docs/model-benchmarking-plan.md; assert the step exists between the performance and decision sections
  - test-tags: MANUAL
  - log: 2026-12-08T21:18:36Z @cc added
  - log: 2026-12-08T21:47:14Z @cc closed
  - log: 2026-12-08T22:06:14Z @cc edited evidence "read the section list: section 7 Post-inference post-processing and harness setup sits between section 5 Performance protocol and section 9 Decision and records; sections 6-11 renumbered and no in-file numbering references left" -> "read the section list: section 7 Post-inference post-processing and harness setup sits between section 5 Performance protocol and section 9 Decision and records; old sections 7-10 became 8-11 and no stale in-file numbering reference remains"
- [x] `ACC-LADR-43-STRIP` **Thinking strip lever** - HIGH; the step names prior-turn thinking removal from the request history as a lever and gives the control that does it: preserve_thinking false, the serving flag, or the harness setting, with the server default
  - evidence: read section 7: preserve_thinking=false per request and the --default-chat-template-kwargs server default are stated, the active tool loop keeps its reasoning, and the controls cite report 31 as verified-local
  - test: read the step; assert the lever, its control and the server default are stated with report 31 as the source
  - test-tags: MANUAL
  - log: 2026-12-08T21:18:36Z @cc added
  - log: 2026-12-08T21:47:16Z @cc closed
- [x] `ACC-LADR-44-CAP` **Reasoning effort cap** - HIGH; the step names the per-request reasoning effort cap as a lever, with the accepted levels xhigh/high/low/off or the serving equivalent and the server default
  - evidence: read section 7: reasoning_effort xhigh/high/low/none (none lowered to off; off is the encoder level) with default high, --reasoning-effort-map and thinking_token_budget on vLLM, --reasoning-budget on llama.cpp, all cited to report 31
  - test: read the step; assert the levels and the default are stated
  - test-tags: MANUAL
  - log: 2026-12-08T21:18:36Z @cc added
  - log: 2026-12-08T21:47:17Z @cc closed
  - log: 2026-12-08T22:06:16Z @cc edited evidence "read section 7: reasoning_effort xhigh/high/low/off with default high, --reasoning-effort-map and thinking_token_budget on vLLM, --reasoning-budget on llama.cpp, all cited to report 31" -> "read section 7: reasoning_effort xhigh/high/low/none (none lowered to off; off is the encoder level) with default high, --reasoning-effort-map and thinking_token_budget on vLLM, --reasoning-budget on llama.cpp, all cited to report 31"
- [x] `ACC-LADR-45-HARNESS` **Harness setup stage** - HIGH; the step defines the best harness setup as a measured stage: which harness, what it sends and does not resend in the history, and where the pass-rate bar and its task set are registered
  - evidence: read section 7: Claude Code and DeepSeek Harness 0.1.5-rc.1 named, the reasoning-field history policy stated, and the pass-rate bar and task set registered to the model's hypothesis document
  - test: read the step; assert the harness, its history policy and the bar's registration are stated
  - test-tags: MANUAL
  - log: 2026-12-08T21:18:36Z @cc added
  - log: 2026-12-08T21:47:17Z @cc closed
  - log: 2026-12-08T22:06:04Z @cc amended text "the step defines the best harness setup as a measured stage: which harness, what it sends and does not resend in the history, and the agentic pass rate bar at that setup" -> "the step defines the best harness setup as a measured stage: which harness, what it sends and does not resend in the history, and where the pass-rate bar and its task set are registered"
  - log: 2026-12-08T22:06:05Z @cc edited test "read the step; assert the harness, its history policy and a pass rate bar are stated" -> "read the step; assert the harness, its history policy and the bar's registration are stated"
  - log: 2026-12-08T22:06:07Z @cc edited evidence "read section 7: Claude Code and DeepSeek Harness 0.1.5-rc.1 named, the reasoning-field history policy stated, and the bar at least 7 of 8 runs within the 25-point refutation line" -> "read section 7: Claude Code and DeepSeek Harness 0.1.5-rc.1 named, the reasoning-field history policy stated, and the pass-rate bar and task set registered to the model's hypothesis document"
- [x] `ACC-LADR-46-ORDER` **Agentic at best setup** - MEDIUM; the agentic section runs the pass rate measurement at the best post-inference and harness setup, not at the default client settings
  - evidence: read section 8 Agentic tests: the added bullet runs every trial at the section 7 post-inference and harness setup, not at engine and client defaults
  - test: read the agentic section; assert it takes the post-inference and harness setup as its input
  - test-tags: MANUAL
  - log: 2026-12-08T21:18:36Z @cc added
  - log: 2026-12-08T21:47:17Z @cc closed
- [x] `ACC-LADR-47-EVIDENCE` **Controls cited and labelled** - MEDIUM; each control the step names cites reports/research/qwen4/31-qwen4-reasoning-history-2026-12-08.md and is labelled verified, documented or proposed
  - evidence: opened section 7 against report 31: every control carries verified-local, documented-upstream or proposed, and the live server behaviours are marked proposed
  - test: open the step and report 31; assert every named control appears in the report with a label
  - test-tags: MANUAL
  - log: 2026-12-08T21:18:36Z @cc added
  - log: 2026-12-08T21:47:18Z @cc closed
- [x] `ACC-LADR-48-LIVE` **Live strip check** - MEDIUM; the step carries a live check that compares prompt tokens for a request carrying thinking in the history against one without it, and shows equal counts when the strip is on
  - evidence: live check on Qwen4-35B-A3B-FP8 vLLM with launch flag --default-chat-template-kwargs {"preserve_thinking": false}: prompt_tokens A1=50 A2=50 prior-turn strip, B1=236 B2=44 active-loop kept (delta 192); server stopped 2026-12-08T22:24:40Z, no vllm serve process, port 8080 no listener, CUDA free memory matches the pre-load gate on indexes 1 and 2
  - test: run the step's check against the vLLM endpoint; assert the counts are equal and the rendered prompt has no prior-turn thinking
  - test-tags: FUNCTIONAL
  - log: 2026-12-08T21:18:36Z @cc added
  - log: 2026-12-08T22:26:58Z @cc closed

## Decision models `DECIDE`

Local calibrated decision models: selection, benchmarks, fine-tuning and serving

- log: 2026-12-09T15:57:53Z @cc category created

- [x] `ACC-DECIDE-49-SURVEY` **Candidate survey** - HIGH; every open local calibrated decision model is surveyed with repository id, licence, weight size, claimed benchmark and source URL in docs/experiments/decision-models-experiments.md
  - evidence: survey in docs/experiments/decision-models-experiments.md with repo, licence, size, claimed benchmark and source URL per candidate; the discovery verifier corrected 8 wrong claims (discovery/verify.md); basal family added later with its own survey
  - test: open the document; every candidate row carries a repository id and a source URL
  - test-tags: MANUAL
  - log: 2026-12-09T15:57:53Z @cc added
  - log: 2026-12-10T02:30:04Z @cc closed
- [x] `ACC-DECIDE-50-BENCH` **Benchmark imported** - HIGH; the decision benchmark is downloaded to a fixed local path with source, revision, licence and checksum recorded
  - evidence: JevBench v1.4.2.2 imported to data/external/jevbench at commit fcc69279 with MIT licence, protocol v1.2 and the four dataset hashes recorded (tmp/workflows/decision-models/benchmark-import/import.md, verify.md)
  - test: rerun the recorded fetch command; the checksum matches
  - test-tags: MANUAL
  - log: 2026-12-09T15:58:02Z @cc added
  - log: 2026-12-10T02:30:04Z @cc closed
- [x] `ACC-DECIDE-51-SPLITS` **Splits fixed before scoring** - HIGH; hold-out and cross-validation folds are fixed and stored before any model is scored, and no item sits in two folds
  - evidence: JevBench grouped 5-fold split fixed with seed 42 (measure/splits-jevbench.json) before scoring; the fine-tune source-grouped split fixed with folds.json and verified: no component, parent id or evidence text straddles train/dev/cal/test (hallu-data/verify-fix2.md)
  - test: rerun the split script; the fold assignment is byte-identical and no item id repeats
  - test-tags: MANUAL
  - log: 2026-12-09T15:58:02Z @cc added
  - log: 2026-12-10T02:30:04Z @cc closed
- [x] `ACC-DECIDE-52-HOLDOUT` **Held-out evaluation** - HIGH; every scored model is evaluated once on the untouched hold-out set, with accuracy, ECE, Brier and per-class confusion recorded
  - evidence: every scored model evaluated once on the untouched 231-item set with accuracy, ECE, Brier, NLL and confusion in measure/eval-*.json, basal/eval-*.json and hallu-eval results; the fine-tuned arms on 17,969 held-out sources
  - test: run the evaluate command on the stored hold-out; the report carries all four metrics
  - test-tags: MANUAL
  - log: 2026-12-09T15:58:02Z @cc added
  - log: 2026-12-10T02:30:04Z @cc closed
- [ ] `ACC-DECIDE-53-CV` **Cross-validation spread** - HIGH; fine-tuning results carry the mean and spread over the fixed folds, not a single run
  - test: read the results table; every fine-tuned model shows per-fold values and the mean
  - test-tags: MANUAL
  - log: 2026-12-09T15:58:02Z @cc added
  - log: 2026-12-10T06:07:48Z @cc owner deferred the cross-validation behind the quantization campaign (2026-12-10); the five folds are trained and scoring, closure after the quant records
  - log: 2026-12-11T08:11:56Z @cc closed
  - log: 2026-12-11T08:22:52Z @cc reopened; evidence retired: tmp/workflows/decision-models/cv-eval/cv-results.md: five folds over 89,941 train+dev rows, decider-sharp recipe; accuracy mean 0.8504 SD 0.0049, ECE mean 0.0096 SD 0.0041; recorded in the fine-tune recipe (Setup 2, Cross-validation) and E01-H4; reason: test needs every fine-tuned model; only decider-sharp has folds; owner ordered jevstyle-sharp 5-fold CV 2026-12-11
- [x] `ACC-DECIDE-54-CHOICE` **Model chosen across axes** - CRITICAL; the model is chosen on measured performance, accuracy, calibration, capabilities, fine-tuning capacity and 24 GB deployment fit, with rejected candidates and their numbers recorded
  - evidence: primary decision model = Jev-Style 2B v4 (acc 0.7489, ECE 0.0799, 12.45 ms p50, 38.27 dps, 8,069 MiB; 16.5 ms on 24 GB); rejected AutoTrust 27B 0.8615/93,511 MiB, decider-35b 86.62 dps/87,671 MiB, basal-max 0.8268/34.6 ms, decider-2b NLL 2.2576, basal-mini; evidence tmp/workflows/decision-models/measure/results.md, basal/results.md, hallu-eval/results.md, twentyfour-gb/summary-jev-style-2b-v4-24gb.json; section Model choice in docs/experiments/decision-models-experiments.md
  - test: the recipe names the winner, every rejected candidate and the number that decided each
  - test-tags: MANUAL
  - log: 2026-12-09T15:58:03Z @cc added
  - log: 2026-12-09T17:08:59Z @cc amended text "the model is chosen on measured performance, accuracy, calibration, capabilities and fine-tuning potential, with rejected candidates and their numbers recorded" -> "the model is chosen on measured performance, accuracy, calibration, capabilities, fine-tuning capacity and 24 GB deployment fit, with rejected candidates and their numbers recorded"; reason: owner focus 2026-12-09: calibrated probability outputs not LLM judge, ultrafast, 24 GB card, fine-tuning capacity
  - log: 2026-12-10T01:52:28Z @cc closed
- [x] `ACC-DECIDE-55-PERF` **Rig performance measured** - HIGH; single-request latency and batched throughput are measured on this workstation for the shortlist and recorded with batch size and card
  - evidence: p50 and batch-64 throughput measured for six models on this rig with card and batch recorded: Jev-Style 12.45 ms/38.27 dps, decider-2b 12.76/34.20, basal-mini 16.9/20.83, decider-35b 29.04/86.62, basal-max 34.6/10.34, AutoTrust 154.38/13.86; measure/results.md and basal/results.md
  - test: rerun the timed client on the recorded card; latency is within the recorded spread
  - test-tags: MANUAL
  - log: 2026-12-09T15:58:03Z @cc added
  - log: 2026-12-10T02:15:30Z @cc closed
- [x] `ACC-DECIDE-56-FT-SHARP` **Fine-tuning with sharp labels** - HIGH; the chosen model is fine-tuned for hallucination detection on the groundrails public corpora - RAGTruth MIT plus LettuceDetect v2 prose and the RAGBench safe core CC-BY-4.0 - with hard labels, and held-out accuracy and calibration are recorded
  - evidence: decider-sharp and jevstyle-sharp fine-tuned on the 120k groundrails rows; held-out test acc 0.8540/0.8561, ECE 0.0036/0.0443, JevBench 0.6277/0.5281; results in tmp/workflows/decision-models/hallu-eval/results.md, E01-H4 Confirmed
  - test: rerun the recorded fine-tune command and evaluate on the hold-out
  - test-tags: MANUAL
  - log: 2026-12-09T15:58:07Z @cc added
  - log: 2026-12-09T19:04:29Z @cc amended text "the chosen model is fine-tuned on the public dataset with hard labels, and its hold-out accuracy and calibration are recorded" -> "the chosen model is fine-tuned for hallucination detection on the groundrails public corpora - RAGTruth MIT plus LettuceDetect v2 prose and the RAGBench safe core CC-BY-4.0 - with hard labels, and held-out accuracy and calibration are recorded"
  - log: 2026-12-10T01:49:50Z @cc closed
- [x] `ACC-DECIDE-57-FT-SMOOTH` **Fine-tuning with label smoothing** - HIGH; the same hallucination-detection fine-tune is repeated with label smoothing 0.05-0.10 on the same rows, and its held-out result is compared with the sharp run
  - evidence: jevstyle-smooth and decider-smooth on the same rows; test acc 0.8536/0.8433, ECE 0.0365/0.0191; compared with sharp in E01-H5, which is Refuted as a general claim (Jev ECE fell, decider rose) - results.md
  - test: compare the two result rows; the smoothing value is recorded and the metric difference stated
  - test-tags: MANUAL
  - log: 2026-12-09T15:58:07Z @cc added
  - log: 2026-12-09T19:04:29Z @cc amended text "the same fine-tuning is repeated with label smoothing on multi-category questions, and its hold-out result is compared with the sharp run" -> "the same hallucination-detection fine-tune is repeated with label smoothing 0.05-0.10 on the same rows, and its held-out result is compared with the sharp run"
  - log: 2026-12-10T01:49:50Z @cc closed
- [x] `ACC-DECIDE-58-FT-COMPARE` **Fine-tune comparison across models** - HIGH; at least two candidate models are fine-tuned for hallucination detection on identical data and grouped splits, and the comparison states each model's strength
  - evidence: two families on identical source-grouped splits; decider leads ECE by 0.0394 (95 percent CI 0.0337-0.0443 excluding zero), accuracy 0.8540 vs 0.8561; strengths recorded in results.md and E01-H6 Confirmed
  - test: the results table carries both models on the same folds and hold-out
  - test-tags: MANUAL
  - log: 2026-12-09T15:58:07Z @cc added
  - log: 2026-12-09T19:04:29Z @cc amended text "at least two candidate models are fine-tuned on identical data and splits, and the comparison states each model's strength" -> "at least two candidate models are fine-tuned for hallucination detection on identical data and grouped splits, and the comparison states each model's strength"
  - log: 2026-12-10T01:49:50Z @cc closed
- [x] `ACC-DECIDE-59-DEPLOY` **Deployment recipe** - HIGH; a deployment recipe in docs/recipes/models/ starts the service from a clean state with the exact command and a passing health check
  - evidence: docs/recipes/models/jev-style-2b-decision-v4.md: exact serve command with CUDA_VISIBLE_DEVICES=2, jev-style 0.6.3 flags verified against serve --help, /healthz ok after 70 s (72 GB) and 32.1 s (24 GB)
  - test: stop the service, follow the recipe, query the health endpoint
  - test-tags: MANUAL
  - log: 2026-12-09T15:58:07Z @cc added
  - log: 2026-12-10T02:05:24Z @cc closed
- [x] `ACC-DECIDE-60-FT-RECIPE` **Fine-tuning recipe** - HIGH; a fine-tuning recipe records dataset, splits, hyperparameters, label smoothing, seeds and the reproduce command
  - evidence: docs/recipes/models/jev-style-2b-hallucination-finetune.md: 120,000-row dataset with manifest hashes, source-grouped splits, hyperparameter table with label smoothing 0.0/0.05, seed 0, and the exact build/train commands
  - test: follow the recipe from a fresh environment; the same split and seed reproduce
  - test-tags: MANUAL
  - log: 2026-12-09T15:58:07Z @cc added
  - log: 2026-12-10T02:05:27Z @cc closed
- [x] `ACC-DECIDE-61-API` **Typed question API** - HIGH; the served API answers typed questions with calibrated probabilities in the documented schema, covers each question type and rejects malformed input
  - evidence: 49/49 API checks on the served Jev-Style 2B v4: noul/choice/score/multi-question schema, probabilities sum 1, six malformed inputs 422 with the server healthy, p50 12.15 ms; calibration evidence ECE 0.0799 on 231 JevBench items (measure/results.md, recipe); tests/test_systemone_schema.py 4 passed; report tmp/workflows/decision-models/api-test/api-test.md
  - test: send one valid question per type and one malformed request; schema and error code match
  - test-tags: MANUAL
  - log: 2026-12-09T15:58:07Z @cc added
  - log: 2026-12-10T02:11:31Z @cc closed
  - log: 2026-12-10T02:15:14Z @cc reopened; evidence retired: report tmp/workflows/decision-models/api-test/api-test.md: noul, choice, score and multi-question answered in the documented schema with probability vectors summing to 1 (49/49 checks), six malformed inputs rejected 4xx, p50 12.15 ms; reason: closure evidence must cite the measured calibration (ECE 0.0799), per the criterion text
  - log: 2026-12-10T02:15:20Z @cc closed
- [x] `ACC-DECIDE-62-USE` **Usage instructions** - MEDIUM; usage instructions cover serving, querying, threshold choice and recalibration on newly labelled data
  - evidence: docs/usage/decision-models.md: serving commands with health waits, /v1/systemone query shape, cal-picked threshold table and the recalibration procedure
  - test: follow the instructions on a fresh shell; a decision is returned
  - test-tags: MANUAL
  - log: 2026-12-09T15:58:08Z @cc added
  - log: 2026-12-10T02:05:28Z @cc closed
- [x] `ACC-DECIDE-63-SOTA-SKILL` **Decision models in records and skill** - MEDIUM; the SOTA document, the README and the my-gpu skill carry decision models as a new model category with its chooser, and the local and global skill copies are byte-equal
  - evidence: SOTA doc, README and my-gpu skill carry the decision-model category (chooser, benchmarks, 18 recipes); .claude/skills/my-gpu equals ~/.agents/skills/my-gpu and /mnt/kolomolo-skills/skills/my-gpu byte for byte; pytest tests/ 24 passed
  - test: run the export verify stage; the two copies are byte-equal
  - test-tags: MANUAL
  - log: 2026-12-09T15:58:08Z @cc added
  - log: 2026-12-10T02:29:26Z @cc closed
- [x] `ACC-DECIDE-64-BENCH-TABLES` **Measured numbers in the tables** - MEDIUM; the SOTA benchmark tables carry the measured decision-model numbers with model, batch and card, each traceable to its recipe
  - evidence: SOTA Performance carries the decision tables with model, card, p50 and batch-64 dps on every row, plus the specialists table with card and source; every number traced to measure, basal and hallu-eval results and to the recipes
  - test: trace every number in the skill table to its recipe line
  - test-tags: MANUAL
  - log: 2026-12-09T15:58:08Z @cc added
  - log: 2026-12-10T02:29:27Z @cc closed
- [x] `ACC-DECIDE-65-FIT-CARD24` **24 GB deployment fit** - HIGH; every candidate's peak VRAM at load and under the 231-item loop is recorded, and the chosen model's serving command fits the 23.87 GiB 24 GB card budget
  - evidence: every candidate's VRAM recorded (AutoTrust 93,511; decider-35b 87,671; basal-max 23,039; decider-2b 13,399; basal-mini 11,923; Jev-Style 8,069 MiB); the chosen Jev-Style served 231/231 on the 24 GB card at 16.5 ms p50 with 13.74 GiB headroom; twentyfour-gb/fit.md
  - test: start the chosen model on the 24 GB card from the recipe and read peak VRAM and item latency against the record
  - test-tags: MANUAL
  - log: 2026-12-09T17:09:04Z @cc added
  - log: 2026-12-10T02:15:30Z @cc closed
- [x] `ACC-DECIDE-66-HALLU-DATA` **Hallucination fine-tune data contract** - HIGH; the fine-tune data comes only from the groundrails repo's fetched public corpora with per-dataset licences recorded; no non-commercial source is included; splits are grouped by evidence source so no source straddles train, calibration or test; counts, licences and hashes are in a manifest
  - evidence: 120,000 rows from RAGTruth, RAGTruth-translated, LettuceDetect prose and RAGBench safe core; 0 components/parent ids/evidence texts across splits after fix2; manifest hashes and licences recorded; tmp/workflows/decision-models/hallu-data/{data.md,fix2.md,verify-fix2.md}
  - test: read the manifest and rerun the source-group check; a source in two splits fails
  - test-tags: UNIT
  - log: 2026-12-09T19:04:30Z @cc added
  - log: 2026-12-10T01:49:50Z @cc closed
- [x] `ACC-DECIDE-67-HALLU-EVAL` **Hallucination calibration evaluation** - HIGH; each fine-tuned model is scored on held-out sources with accuracy, ECE, Brier, NLL and risk-coverage at 1, 5 and 10 percent error targets, and the sharp versus smoothed difference is recorded with its fold spread
  - evidence: five arms scored on 17,969 held-out rows with ECE/Brier/NLL, cal-fitted temperature, risk-coverage at 1/5/10 percent (corrected, DEF-TOOL-14 closed) and 231-item JevBench retention; results.md and verify.md
  - test: run the hallu evaluation harness on the held-out predictions and compare with the recorded report
  - test-tags: MANUAL
  - log: 2026-12-09T19:04:30Z @cc added
  - log: 2026-12-10T01:49:50Z @cc closed
- [x] `ACC-DECIDE-68-HALLU-REF` **RLCD research library** - HIGH; the RLCD research library is complete: TypeSafe's own RLCD statements, the System One decision-model guide, the RLCD contrastive-distillation paper, and the NVIDIA calibration papers are downloaded to references/papers/ with digests, and each digest separates measured results from vendor claims
  - evidence: 11 PDFs and 11 digests in references/papers/ (TypeSafe primer, System One guide, academic RLCD, NVIDIA FIRST, SaySelf, CLM, calibrated-decisions audit, Jev authorization audit, risk-budgeted calibration, Gneiting-Raftery, Guo), cited from E01-H8 in docs/experiments/decision-models-experiments.md; every digest separates measured results from vendor claims
  - test: read the library; a cited source without both the PDF and the digest fails
  - test-tags: MANUAL
  - log: 2026-12-09T20:23:33Z @cc added
  - log: 2026-12-09T20:36:08Z @cc closed
- [x] `ACC-DECIDE-69-HALLU-OBJ` **Calibration objective evidence** - HIGH; the fine-tune objective review names the proper scoring rule and contrastive methods it tests (TypeSafe RLCD, NVIDIA FIRST soft-label distillation, SaySelf confidence RL) with sources and what is verifiable; the Brier-primary arm is judged on ECE, Brier, NLL and risk-coverage against the sharp arm at bounded accuracy cost
  - evidence: objective review with 11 digests in references/papers/ cited from E01-H8; Brier-primary arm judged against sharp (ECE 0.0449 vs 0.0443, accuracy 0.8560 vs 0.8561) and E01-H8 recorded Refuted
  - test: read the objective review and the E01-H8 result; a method claim without a source or without its calibration metric fails
  - test-tags: MANUAL
  - log: 2026-12-09T20:23:45Z @cc added
  - log: 2026-12-10T01:49:50Z @cc closed
- [x] `ACC-DECIDE-70-QUANT-SWEEP` **Aggressive quantization measured on the held-out test split** - HIGH; Every quantized arm that loads scores the 17,969-row held-out test split and reports accuracy, ECE raw and fitted, Brier and NLL against its bf16 fine-tune, so the drop by bit width and technique is recorded from 8-bit down to 4-bit.
  - evidence: quant/results.md: 11 arms scored 17,969/17,969 test and 12,090/12,090 cal with zero failures, drop vs bf16 per arm; sweep-verify recomputed all 11 exactly; records-fix regenerated with full-precision controls, readings unchanged (E02-H9 and H10 Confirmed, H12 Refuted)
  - test: the results table carries one row per arm with the four metrics and its drop against the bf16 arm
  - test-tags: MANUAL
  - log: 2026-12-10T06:07:34Z @cc added
  - log: 2026-12-11T07:53:22Z @cc closed
- [ ] `ACC-DECIDE-71-QUANT-SMOOTH` **SmoothQuant-style outlier mitigation at equal bit width** - HIGH; At each bit width measured, a SmoothQuant-style smoothing arm (per-channel activation scaling that migrates activation outliers into the weights) scores the same split as the unsmoothed arm, and the difference in accuracy and ECE drop is recorded; a null result is recorded with its numbers.
  - test: read the comparison table; both arms share the split, metric and bit width, and the difference is stated
  - test-tags: MANUAL
  - log: 2026-12-10T06:07:34Z @cc added
- [ ] `ACC-DECIDE-72-QUANT-CHOICE` **Deployment quantization chosen per fine-tuned model** - MEDIUM; The recipe and the SOTA name two picks for each fine-tuned model within the accuracy and calibration bars: the fastest setup (deployment row) and the most aggressive setup (footprint row), each with its measured metrics, the bf16 control and the serving command; owner decision 2026-12-11
  - test: the recipe Pick table and the SOTA carry the chosen quantization with its numbers
  - test-tags: MANUAL
  - log: 2026-12-10T06:07:34Z @cc added
  - log: 2026-12-11T10:33:42Z @cc amended title "Deployment quantization chosen per fine-tuned model" -> "Deployment quantization chosen per fine-tuned model"; text "The recipe and the SOTA name the chosen quantization for each fine-tuned model - the most aggressive setup within the accuracy and calibration bars - with its measured metrics, the bf16 control and the serving command." -> "MEDIUM; The recipe and the SOTA name two picks for each fine-tuned model within the accuracy and calibration bars: the fastest setup (deployment row) and the most aggressive setup (footprint row), each with its measured metrics, the bf16 control and the serving command; owner decision 2026-12-11"
  - log: 2026-12-11T10:33:43Z @cc owner chose two picks 2026-12-11: decider-sharp FP8 native deploys (p50 18.90 ms), NVFP4 is the footprint row (p50 76.82 ms); jevstyle-sharp NF4 in both rows
- [x] `ACC-DECIDE-73-QUANT-STACK` **Quantization stacks surveyed for the fine-tuned decision models** - HIGH; The quantization paths for jevstyle-sharp and decider-sharp are surveyed - int8 weight-only, int8 weight-activation, FP8, NVFP4, NF4, GPTQ and AWQ, each with library, version and load path - and the arm list is fixed before any measurement; an arm without a working load path is excluded with its reason.
  - evidence: survey.json fixes 17 arms with library, version and load path; install.json records torchao 0.18.0, bnb 0.50.2, gptqmodel 7.14.0; the smoke admits 11 and records 6 exclusions with exact causes; the design verifier passed every version and bar
  - test: the survey names each arm's library, version and load path; every excluded arm carries its reason
  - test-tags: MANUAL
  - log: 2026-12-10T06:07:40Z @cc added
  - log: 2026-12-10T17:02:16Z @cc closed
- [x] `ACC-DECIDE-74-BASAL-CHECK` **Basal fine-tuning capability verified against the engine source** - MEDIUM; The decision-model record attributes basal's missing fine-tuning to the published engine's refusal - basal-finetune refuses any model served with other attention masks (the two-way basal-3.0 family) and the ModelOpt FP8 checkpoints, per basal/finetune.py refused() via derive.reading_refused and derive.modelopt_refused - instead of a one-way causal training claim.
  - evidence: basal-check verify.md: finetune.refused, derive.reading_refused, derive.modelopt_refused and the refusal test quoted from engine v3.0.3; the corrected Model choice lines and the chooser line carry the refusal; the two verifier findings concern the concurrent E02 registration and the reference-copy sync, not the basal text
  - test: quote finetune.refused, derive.reading_refused, derive.modelopt_refused and tests/test_finetune.py::test_refuses_models_read_with_other_masks; read the corrected Model choice lines
  - test-tags: MANUAL
  - log: 2026-12-10T06:07:40Z @cc added
  - log: 2026-12-10T06:10:51Z @cc closed
- [ ] `ACC-DECIDE-75-BASAL-FP8` **Basal FP8 cost measured locally** - HIGH; bf16 and FP8 basal-3.0-max and basal-3.0-mini score the 231 JevBench items on the same card and engine, with accuracy, ECE, Brier, NLL, top-answer agreement with bf16, p50 and VRAM recorded per build.
  - test: read the basal quantization table; four builds, same card and engine, every metric present
  - test-tags: MANUAL
  - log: 2026-12-11T08:02:50Z @cc added
- [ ] `ACC-DECIDE-76-BASAL-SUB8` **Basal below 8 bits measured or excluded with cause** - HIGH; Each sub-8-bit basal arm (RTN int4, NVFP4, NF4, GPTQ int4, weight-only through the two-way engine) scores the 231 JevBench items against bf16, or is excluded with its exact error; simulated arms state that they carry no memory or speed gain.
  - test: read the sub-8-bit rows; each has metrics or an exact exclusion reason
  - test-tags: MANUAL
  - log: 2026-12-11T08:02:50Z @cc added
- [ ] `ACC-DECIDE-77-BASAL-GATE` **Basal two-way training forward matches the engine** - HIGH; Before any basal training, the two-way training forward and the basal engine score the same 50 hallucination cal rows; the max absolute probability difference, argmax agreement and the causal-mask control are recorded per size, and a size that fails is recorded as infeasible.
  - test: read gate.json per size: diff, agreement, causal control
  - test-tags: MANUAL
  - log: 2026-12-11T08:08:34Z @cc added
- [ ] `ACC-DECIDE-78-BASAL-FT` **Basal fine-tuned and scored on the held-out split** - HIGH; Each gate-passing basal size is LoRA fine-tuned on the 72,003 train rows and scored on the 17,969-row test, cal and JevBench 231 with accuracy, raw and fitted ECE, Brier, NLL and lift over its base, beside jevstyle-sharp and decider-sharp.
  - test: read the basal fine-tune results table; base, trained and reference rows on one split
  - test-tags: MANUAL
  - log: 2026-12-11T08:08:34Z @cc added
- [ ] `ACC-DECIDE-79-CPU-STACK` **CPU runtimes surveyed** - HIGH; ONNX Runtime and vLLM CPU backend tried for Jev-Style 2B v4, jevstyle-sharp and decider-sharp with GPUs hidden (CUDA_VISIBLE_DEVICES empty); each model and runtime records version, install command, and a served answer or the exact refusal
  - test: survey table: 3 models x 2 runtimes, each with status and evidence or error text
  - test-tags: MANUAL
  - log: 2026-12-11T08:41:49Z @cc added
- [ ] `ACC-DECIDE-80-CPU-BENCH` **CPU-only latency and quality measured** - HIGH; every working CPU path scores the split its GPU control scored (hallu test split for the specialists, JevBench 231 for the primary) with GPUs hidden; p50 and p90 ms at concurrency 1, accuracy and ECE against the GPU bf16 control; CPU model and thread count recorded
  - test: CPU results table per model and runtime beside its GPU bf16 control row
  - test-tags: MANUAL
  - log: 2026-12-11T08:41:49Z @cc added
- [ ] `ACC-DECIDE-81-CPU-MINRT` **Minimum local runtime per model** - HIGH; for each model the smallest dependency set that answers a typed question on CPU, measured: packages, install size on disk, RAM at load, cold start seconds, p50 ms; torch-free where the runtime allows
  - test: one minimum-runtime row per model with the five measured values and its install command
  - test-tags: MANUAL
  - log: 2026-12-11T08:41:49Z @cc added
- [ ] `ACC-DECIDE-82-SIZES` **Model sizes recorded** - MEDIUM; every decision model and quantized arm carries parameter count, on-disk size (measured where a file exists, computed and labelled where not) and memory at load, in its recipe
  - test: recipe size table: each model and arm has params, disk size and memory at load, computed values labelled
  - test-tags: MANUAL
  - log: 2026-12-11T08:41:49Z @cc added
- [ ] `ACC-DECIDE-83-CPU-RECORD` **CPU results in the records** - MEDIUM; CPU rows in each model recipe with status (winner, recorded, not recommended), a CPU line in the SOTA chooser, skill copies exported
  - test: recipes, SOTA chooser and the three skill copies carry the CPU rows
  - test-tags: MANUAL
  - log: 2026-12-11T08:41:50Z @cc added

