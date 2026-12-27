---
name: deepseek-v41-flash-1017
description: "Use when an agent harness needs DeepSeek V4.1 Flash-1017 (DeepSeek V4.1, 1017, 763B MoE): the agent harness model on one lane, one agent task per agent harness run with a long 262,144-token context on a single lane, NInfer with WaveCut IQ1_M 1.75 and DSpark at 3 drafts on the agent harness lane; also one user or multi-agent work with many users: the WaveCut Coder IQ2_XXS build, RTX PRO 6000 alone."
---

# DeepSeek V4.1 Flash-1017 on this rig

DeepSeek V4.1 Flash-1017 is a mixture-of-experts model with 763B total parameters and 16B active parameters in decode, under the MIT license. The best single-user setup measured here is NInfer 2026-12-03.2 on the WaveCut Coder IQ2_XXS artifact, one RTX PRO 6000, at 114.05 tok/s single-stream mean at 512 completion tokens with the DSpark drafter at its 5-draft block and every expert on the card, 114 percent of the 100 tok/s target; the build is expert-pruned (192 of 384 routed experts a layer) and scored 60/60 = 100.0% on the fixed 60-item set against the hosted 60/60 (report 27); the reference scores 100 percent, so the set cannot resolve drops under about 5 points. The best many-user setup is the same artifact without the drafter at 32 lanes, 28.80 tok/s per request at 8 requests with a 0.12 s mean first-token wait and 291.9 tok/s mean aggregate at 32. These readings are legacy lower-context diagnostics at 32,768 context, measured before the maximum-context rule; not current protocol results and not comparable like for like with the 1,048,576-context readings. Last changed: 2026-12-07.

The newer release has its own recipe, [DeepSeek V4.1 Flash-1214](deepseek-v41-flash-1214.md): measured on 2026-12-15 with this recipe's winner setups on NInfer-all 2026-12-15.1, the full 1214 build replaces no winner here; the one-card cut of the 1214 build to Setup 20's expert list reads 117.40 tok/s mean at 512 tokens on that engine against Setup 20's 114.05. Both 117.40 and 114.05 are legacy lower-context diagnostics at 32,768 context, measured before the maximum-context rule; not current protocol results and not comparable like for like with the 1,048,576-context readings.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Single user: one request at a time, single-stream mean at 512 completion tokens | NInfer 2026-12-03.2, WaveCut Coder IQ2_XXS, DSpark drafter, RTX PRO 6000 alone | 114.05 tok/s mean at 512 tokens, 114% of the target; 115.43 maximum and 109.67 mean at 128 tokens; legacy lower-context diagnostic at 32,768 context, measured before the maximum-context rule; not a current protocol result and not comparable like for like with the 1,048,576-context readings | 100 tok/s | [Setup 20](#setup-20---ninfer-2026-12-032--dspark-drafter-wavecut-coder-iq2_xxs-one-card) |
| Multi-agent and multi-user: per-request speed that stays high as requests are added | NInfer 2026-12-03.2, WaveCut Coder IQ2_XXS, no drafter, 32 lanes, RTX PRO 6000 alone | 45.3 / 28.80 tok/s per request at 4 / 8 requests; 0.12 s mean first-token wait at 8; 291.9 tok/s mean aggregate at 32 (299.4 maximum); legacy lower-context diagnostics at 32,768 context, measured before the maximum-context rule; not current protocol results and not comparable like for like with the 1,048,576-context readings | per-request speed holds as requests are added | [Setup 23](#setup-23---ninfer-2026-12-032-wavecut-coder-iq2_xxs-32-lanes-one-card) |
| Multi-agent - coding harness: one agent task under the DeepSeek Harness 0.1.5-rc.1 goal-round scaffold | NInfer 2026-12-03.2, WaveCut IQ1_M 1.75, DSpark drafter at 3 drafts, 262,144-token context, one lane, routed experts in host RAM, RTX PRO 6000 alone (serve line in report 29) | 8 of 8 runs of jupyterlab-hello-anim passed, each with reward 1 and 6 of 6 verifier checks; median 386 s Harbor wall per run on a shared host (E31-H145, report 29); one task, harder tasks unmeasured | reward 1 needs all 6 verifier checks; E31-H145 confirms at a pass-rate gap of 10 points or less to the hosted full-precision model, and the hosted arm was dropped | [Setup 15](#setup-15---ninfer-2026-12-032--dspark-drafter-wavecut-iq1_m-175-one-card) |

The previous winners remain recorded in [Setup 1](#setup-1---strata-0213-ista-200-and-225-one-card) and [Setup 2](#setup-2---llamacpp-c1d3746-ista-225-two-cards).

Report 25 named the winners: NInfer with the WaveCut Coder IQ2_XXS artifact leads one user (K1, 114.05 tok/s mean at 512 tokens with DSpark and 5 drafts, every expert on the card) and many users (K2, no drafter, 32 lanes, 28.80 tok/s per request at 8 and 291.9 tok/s mean aggregate at 32). Among the full, unpruned models the leaders are the WaveCut IQ1_M 1.75 bpw repack at 85.50 single (T12) and 26.71 per request with 270.7 mean aggregate at 32 (N-multi175), and Strata 0.2.13 on the ISTA 2.00 set over two cards at 67.20 (T8). The Coder build is expert-pruned and carries that caveat; the IQ1_M repack is 1 bit and scored 60/60 = 100.0% on the fixed 60-item set against the hosted 60/60 (report 27), inside E31-H142's 5-point confirmation band, so its recommendation rests on that measurement; the reference scores 100 percent, so the set cannot resolve drops under about 5 points.

## Model

- **NAS copies removed** - the NAS copies of this model's builds were removed on 2026-12-16 by the owner's order; any rerun must re-download them from the listed Hugging Face repositories
- **ISTA-DASLab GSQ-RCO GGUF** - `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` at revision `65d53bc8be65123e255ff02f3ded958b6dbf54fd` (commit dated 2026-10-28), fetched 2026-12-03. Two sets share one Engram table:
  - IQ2_XXS 2.00 bpw: shards 1-5 are 5,780,704 + 39,535,781,184 + 39,736,712,000 + 39,036,908,384 + 19,923,784,832 bytes; backbone total 138,238,967,104 bytes (138.24 GB / 128.75 GiB); was archived at `/mnt/nas-shared/models/ISTA-DASLab--DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/` with sidecar, removed from the NAS on 2026-12-16; re-download `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` at revision `65d53bc8be65123e255ff02f3ded958b6dbf54fd` to `models/dsv41/ista200/` and recreate the Engram shard-6 link; with the Engram, 248,834,257,920 bytes (248.83 GB / 231.7 GiB)
  - IQ2_XS 2.25 bpw: shards 1-5 are 5,780,704 + 39,581,533,600 + 39,417,972,640 + 39,079,187,648 + 37,141,423,776 bytes; five-shard total 155,225,898,368 bytes (155.23 GB / 144.57 GiB); was archived at `/mnt/nas-shared/models/ISTA-DASLab--DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/` with sidecar, removed from the NAS on 2026-12-16; re-download `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` at revision `65d53bc8be65123e255ff02f3ded958b6dbf54fd` to `models/dsv41/ista225/` and recreate the Engram shard-6 link; six files total 265,821,189,184 bytes (265.82 GB / 247.57 GiB)
  - Engram: `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`, 110,595,290,816 bytes (110.60 GB / 103.00 GiB), IQ4_NL, linked as shard 6 in both local sets; shard 1 carries `split.count = 6` and `split.no = 0`
  - NAS archive: was at `/mnt/nas-shared/models/ISTA-DASLab--DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/` with sidecar `ISTA-DASLab--DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF.md`, removed from the NAS on 2026-12-16; read 2026-12-06 it held the IQ2_XS shards 1-5, the IQ2_XXS shards 1-5 and the shared Engram file; re-download both sets from `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` at revision `65d53bc8be65123e255ff02f3ded958b6dbf54fd`
  - Routed-expert types (header scan, 2026-12-03): the 2.25 set's shard 2 holds 26 IQ2_XXS, 2 IQ2_S and 3 IQ2_XS tensors, lowest 2.0625 bpw; the 2.00 set's shard 2 holds 29 IQ1_M and 7 IQ2_XXS tensors, lowest 1.75 bpw
  - Files, 2.25 set: `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00006.gguf` 5,780,704 B; `...-00002-of-00006.gguf` 39,581,533,600 B; `...-00003-of-00006.gguf` 39,417,972,640 B; `...-00004-of-00006.gguf` 39,079,187,648 B; `...-00005-of-00006.gguf` 37,141,423,776 B; `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` 110,595,290,816 B, linked as `...-00006-of-00006.gguf`
- **WaveCut NInfer artifact** - `WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-NInfer-v3` at revision `1554e6ca`, 125,824,667,392 bytes, with the Engram table `WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-v3` at revision `ba212d1c`, 110,940,717,396 bytes; was archived at `/mnt/nas-shared/models/WaveCut--DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-NInfer-v3/` and `/mnt/nas-shared/models/WaveCut--DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-v3/`, removed from the NAS on 2026-12-16; re-download both repositories at the revisions above
- **WaveCut Coder NInfer artifact** - `WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-NInfer-v3` at revision `613071bf`, 77,148,393,216 bytes, sha256 OK; ISTA-DASLab's coding build with 192 of 384 routed experts a layer (7,680 experts), 61.50 GiB of routed experts; was archived at `/mnt/nas-shared/models/WaveCut--DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-NInfer-v3/` with sidecar, removed from the NAS on 2026-12-16; re-download `WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-NInfer-v3` at revision `613071bf` to `models/dsv41/ninfer-coder/`
- **Converted ISTA 2.00 NInfer artifact** - the ISTA 2.00 GGUF set converted to NInfer format (C0) with the Unsloth DSpark Q8_0 drafter, 146,493,101,056 bytes; the STQ drafter variant (C1) is 142,371,315,200 bytes; derived locally; was archived at `/mnt/nas-shared/models/local--DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-UnslothDSpark-NInfer-v3/` with sidecar, removed from the NAS on 2026-12-16; re-derive it locally from the ISTA 2.00 GGUF set and the Unsloth DSpark Q8_0 drafter, re-downloaded from `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` at revision `65d53bc8be65123e255ff02f3ded958b6dbf54fd` and `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` at revision `dfcee0ec8d6b874c6663eca0fc55d90ab32534c8`, to `models/dsv41/ninfer200/`
- **Report 25 launch variables** - each is a re-acquire target re-downloaded from its named Hugging Face repository at the listed revision to the local path named before serving: `$M175` `models/dsv41/ninfer/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-ninfer-v3.ninfer` from `WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-NInfer-v3` at revision `1554e6ca`; `$TBL` `models/dsv41/ninfer/DeepSeek-V4.1-Flash-Engram-IQ4_NL-ninfer-v3.ninfer` from `WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-v3` at revision `ba212d1c`; `$M200` `models/dsv41/ninfer200/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-UnslothDSpark-ninfer-v3.ninfer` from the locally converted ISTA 2.00 NInfer artifact above (re-derived locally, not on the Hub); `$MC` `models/dsv41/ninfer-coder/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-ninfer-v3.ninfer` from `WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-NInfer-v3` at revision `613071bf`; `$G200` `models/dsv41/ista200/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf` from `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` at revision `65d53bc8be65123e255ff02f3ded958b6dbf54fd`; `$DRAFT` `models/dsv41/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` from `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` at revision `dfcee0ec8d6b874c6663eca0fc55d90ab32534c8`
- **Unsloth baseline** - `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` at revision `dfcee0ec8d6b874c6663eca0fc55d90ab32534c8`, UD-Q4_K_XL with MXFP4 experts and the Q6_K Engram (161.28 GB / 150.21 GiB), 661.99 GB / 616.53 GiB on disk (661,992,375,265 bytes); the local files were deleted 2026-12-03; was archived at `/mnt/nas-shared/models/unsloth--DeepSeek-V4.1-Flash-1017-GGUF/`, removed from the NAS on 2026-12-16 (it held the DSpark drafter only), so re-download the DSpark drafter, the UD-Q4_K_XL shards and the Q6_K Engram from `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` at revision `dfcee0ec8d6b874c6663eca0fc55d90ab32534c8`
- **diffbot EXL3 3 bpw kit** - `diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000` at revision `df0e545faadd14f8becaee09334b40870a8de141`, 345,571,821,637 bytes; was archived at `/mnt/nas-shared/models/diffbot--DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000/`, removed from the NAS on 2026-12-16; re-download `diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000` at revision `df0e545faadd14f8becaee09334b40870a8de141`; used only by the blocked TP2 trial
- **Builds** - llama.cpp 1.1.0-dev (build 1, commit `c1d3746`), CUDA 13.2, built per [llama.cpp CUDA build (shared)](../shared/llamacpp-build.md); llama.cpp v1.1.1 (build b12977, commit `1579b02`); ik_llama.cpp commit `4c44dea7` (build 5380); Strata 0.2.13 Terminal with the `strata-dsv41` 0.1.59 engine (`712fec6b4297+dsv41+cuda13.0`); NInfer `ninfer-serve` 2026-12-03.2 (ninfer-all master `5e19e3d5`; binary `/home/lab/src/ninfer-all/build-sm120a/apps/ninfer-serve`, not on PATH)
- **License** - MIT (model card)
- **Published quality** - ISTA-DASLab model card, Results and Available files sections, read 2026-12-05: every number at reasoning effort 50; harness, sample counts, seeds and evaluation date not stated; publisher's figures, not measured here. Unsloth disputes the IQ2_XXS row (AIME25 about 95.2, task average 83.68; `refresh-2026-12-03/checkpoints.md`). The card gives no KL-divergence or perplexity figure. The NInfer rows used WaveCut's repack, not ISTA's GGUF file, and whether the card's IQ1_M figures carry over is unchecked. The Coder build's card reports SWE-bench Verified 77.00 and LiveCodeBench v6 88.57 against the release's 81.20 and 89.71 and recommends the unpruned releases for general use. Artificial Analysis page read 2026-12-27 (Intelligence Index v5.1.1, effort max): 31, with AA-Briefcase v1.1 1570, AA-LCR v1.1 82.7%, AutomationBench-AA v1.5 73.5%, Terminal-Bench 4.0 33.8%, Terminal-Bench 4.1 32.3%, Terminal-Bench-Science 0.1 13.8%, FrontierCode-AA 2.0 28.2%, FrontierPhysics 1.1%, GDP.pdf v1.1 34.6%, GDPval-AA v2.1 1746, HLE 43.3%, HLE-Diamond 25.3%, MMMU-Pro 81%, SciCode 55.9%, MLCR-AA 26.7%, CritPt v2 Hard Subset 25.0%, AA-Omniscience v1.1 accuracy 39.60% and non-hallucination rate 35.93%, output speed 252 tok/s (hardware not named).

| Variant | bpw | AIME25 | GPQA-D | LCB v6 | Task average | Recovery |
|---|---:|---:|---:|---:|---:|---:|
| base (FP8 / FP4) | n/a | 100.00 | 90.91 | 89.71 | 93.54 | 100.0% |
| GSQ-RCO IQ1_M | 1.75 | 100.00 | 88.38 | 88.57 | 92.32 | 98.7% |
| GSQ-RCO IQ2_XXS | 2.00 | 100.00 | 90.91 | 89.71 | 93.54 | 100.0% |
| GSQ-RCO IQ2_XS | 2.25 | 100.00 | 90.40 | 89.71 | 93.37 | 99.8% |

External context for the full-precision model: Artificial Analysis Intelligence Index v5.0.2 places DeepSeek V4.1 Flash-1017 at 32 (HLE 43.3, AA-LCR 82.7, SciCode 55.9, Terminal-Bench 4.0 33.8, Terminal-Bench 4.1 32.3, FrontierCode 2.0 28.2, MMMU-Pro 81; report 14, read 2026-12-04).

## Setup 1 - Strata 0.2.13, ISTA 2.00 and 2.25, one card

Status: recorded - the single-user winner of reports 11-23; superseded by Setup 13 (67.20), Setup 15 (85.50) and Setup 20 (114.05). The ISTA 2.25 set is recorded.

### Serve

The frozen stack only: Terminal 0.2.13 with the `strata-dsv41` 0.1.59 engine, `STRATA_UPDATE_CHECK=0` in every command, `strata update` never run.

ISTA 2.00:

```sh
XDG_CONFIG_HOME=/home/lab/strata-dsv41/config \
STRATA_DATA_DIR=/home/lab/strata-dsv41/data \
STRATA_UPDATE_CHECK=0 \
/home/lab/strata-dsv41/bin/strata launch --family deepseek41 --model IST-DAS-2.00bpw \
  --gpu 1 --vision off --context 128k --no-tui --yes
```

ISTA 2.25:

```sh
XDG_CONFIG_HOME=/home/lab/strata-dsv41/config \
STRATA_DATA_DIR=/home/lab/strata-dsv41/data \
STRATA_UPDATE_CHECK=0 \
/home/lab/strata-dsv41/bin/strata launch --family deepseek41 --model IST-DAS-2.25bpw \
  --gpu 1 --vision off --context 128k --no-tui --yes
```

### Measured

Measured 2026-12-04 on the RTX PRO 6000 alone; reports 11, 19 and 20; hypothesis E31-H113 and the working-comfort ranking of 2026-12-05.

Ready and probes: the 2.25 set answered `/v1/models` 70 s after launch and printed the loaded line at 75 s; the 2.00 set answered 42 s after launch. Both sets passed the probes (`4`, `2468`; `stream: false`, `max_tokens` 64, `temperature` 0).

Single stream at 128 completion tokens, three rounds, temperature 0:

| Set | Rounds tok/s | Mean tok/s | Max tok/s | Round TTFT s | Mean TTFT s | Source |
|---|---:|---:|---:|---|---:|---|
| ISTA 2.00 | 28.01 / 73.51 / 60.39 | 54.0 | 73.5 | 2.644 / 0.041 / 0.035 | 0.91 | report 20 |
| ISTA 2.25 | 20.44 / 31.40 / 35.91 | 29.25 | 35.9 | 3.752 / 1.900 / 1.483 | 2.378 | report 11 |

- Totals: 2.00 rounds 4.570 / 1.741 / 2.120 s, mean 2.81 s; 2.25 rounds 6.261 / 4.077 / 3.565 s, mean 4.634 s
- The 2.00 set is faster than the 2.25 set on every throughput row measured for both: 128-token mean 1.85x, 128-token maximum 2.05x, 256-token level-1 mean 1.17x (report 20)

Aggregate at 256 completion tokens, three rounds per level:

| Set | Level | Requests | Agg max | Agg mean | Per-request mean | TTFT mean s |
|---|---:|---:|---:|---:|---:|---:|
| 2.00 | 1 | 3 | 67.1 | 59.6 | 59.6 | 0.8 |
| 2.00 | 2 | 6 | 66.4 | 64.2 | 46.0 | 2.6 |
| 2.00 | 4 | 12 | 60.2 | 57.8 | 29.2 | 7.5 |
| 2.00 | 8 | 24 | 68.2 | 63.6 | 20.8 | 14.8 |
| 2.00 | 16 | 48 | 65.9 | 63.2 | 12.4 | 31.5 |
| 2.00 | 32 | 96 | 68.6 | 64.0 | 7.4 | 62.4 |
| 2.25 | 1 | 3 | 55.3 | 50.8 | 50.8 | 1.0 |
| 2.25 | 2 | 6 | 56.3 | 51.2 | 39.6 | 3.3 |
| 2.25 | 4 | 12 | 52.9 | 52.5 | 27.4 | 8.3 |
| 2.25 | 8 | 24 | 47.6 | 42.4 | 15.1 | 22.1 |
| 2.25 | 16 | 48 | 36.7 | 34.8 | 7.6 | 54.4 |
| 2.25 | 32 | 96 | 51.5 | 45.5 | 5.0 | 94.1 |

Aggregate at 512 completion tokens, three rounds per level:

| Set | Level | Agg max | Agg mean | Per-request mean | TTFT mean s |
|---|---:|---:|---:|---:|---:|
| 2.00 | 1 | 61.4 | 59.2 | 59.2 | 0.9 |
| 2.00 | 2 | 65.5 | 61.2 | 45.3 | 5.0 |
| 2.00 | 4 | 72.3 | 70.3 | 36.6 | 11.0 |
| 2.00 | 8 | 70.9 | 70.1 | 23.4 | 25.8 |
| 2.00 | 16 | 71.3 | 70.7 | 14.5 | 54.6 |
| 2.00 | 32 | 70.7 | 70.4 | 8.4 | 113.5 |
| 2.25 | 1 | 62.3 | 54.0 | 54.01 | 1.25 |
| 2.25 | 2 | 64.1 | 63.8 | 48.33 | 4.02 |
| 2.25 | 4 | 64.7 | 62.0 | 32.81 | 12.24 |
| 2.25 | 8 | 66.1 | 65.4 | 21.78 | 27.67 |
| 2.25 | 16 | 67.8 | 66.1 | 13.38 | 58.48 |
| 2.25 | 32 | 67.7 | 66.7 | 7.98 | 120.60 |

- Half-rate point at 256 tokens: 2.00 level 2 (per-request 45.98 against a nominal 59.56 and a half of 29.78; level 4 measured 29.24, 0.54 below the bar); 2.25 level 4 (per-request 27.45 against a nominal 50.83)
- Half-rate point at 512 tokens: 2.00 level 4 (per-request 36.59 against a nominal 59.19 and a half of 29.60); 2.25 level 4 (per-request 32.81 against a nominal 54.01)
- Level 32 measured 7.36 and 8.39 tok/s per request in the two 2.00 sweeps, far below half, so no 32/64/128 extension ran
- Mean completion time at 512 tokens matches a queue of about 7.7 s per request: 9.8 s at level 1, 12.0 at 2, 20.4 at 4, 35.4 at 8, 66.1 at 16 and 128.2 at 32 on the 2.25 set
- At levels 2 to 32 the aggregate equals the single-request decode rate of about 62 to 67 tok/s on the 2.25 set, so the engine serves one request at a time in arrival order and added requests wait rather than share a batch
- No failed requests: 0 of 3 in each single-stream run and 0 of 189 in each sweep; the 2.00 256 and 512 sweeps held VRAM at 96,242 MiB across 360 and 647 samples at a 2 s interval

VRAM, experts and deployment:

- 2.00: 96,242 MiB of 97,887 MiB during both sweeps, headroom 1,645 MiB; the setup put 10,112 of 15,744 experts (91.20 GB) in VRAM, layers 0-42 plus head, weights 6.58 GB, caches 0.12 GB, and 5,632 experts (48.4 GB) on the CPU lane over 32 threads; the host 1-minute load average was 10.11 at launch, 14.70-36.94 during the 256 sweep and 20.40-39.21 during the 512 sweep
- 2.25: 96,246 MiB of 97,887 MiB during the benchmark, headroom 1,641 MiB; 9,305 experts (93 GB) on the card and 6,055 experts (56 GB) on the CPU from RAM
- The 2.00 pack totals 256,816,952,749 bytes (the six-file backbone plus the 7,976,914,240-byte DSpark drafter and a 5,780,589-byte engram-meta shard); the 2.25 install reused 273,798,103,424 bytes in place, downloaded 651,174,591 bytes (engram-meta 5,780,589; control package 100,087,576; task assets 545,306,426), and its stack occupies 1,598,780,490 bytes with the model set at 265,821,189,679 bytes
- Ready: 42 s for 2.00; 70-75 s for 2.25

Comparison with llama.cpp and with the external report:

- For one stream, Strata 2.00 leads llama.cpp 2.00 by 1.98x on the mean at 128 tokens (54.0 against 27.3), 1.95x at 256 (59.6 against 30.6) and 1.81x at 512 (59.2 against 32.7); its maxima lead by 2.29, 2.10 and 1.85 times
- For many streams, llama.cpp 2.00 leads the aggregate at 32 by 1.80x at 256 tokens (115.1 against 64.0) and 1.41x at 512 (99.1 against 70.4); Strata costs 6,096 MiB more VRAM at 2.00
- The published Strata figure for the 2.25 set is 76.6 tok/s short chat, 84.6 tok/s at 4K context and 83.9 tok/s at 16K on one RTX PRO 6000 with Strata 0.2.9, engine 0.1.55 and DSpark 0.65 on Windows 11 (issue #4816, read 2026-12-03; reported externally, not measured here); the 29.2 mean measured here at 128 tokens is 38 percent of the short-chat figure
- The same-protocol reading at 256 tokens is 50.8 mean against llama.cpp's 27.3, 1.86x on the mean and 1.99x on the maximum (E31-H113); the 128-token pair understates Strata because its 1.0-3.75 s first-token wait is amortised over half as many tokens

### Traps

- The stack is frozen: 0.2.13 with `strata-dsv41` 0.1.59 is the last version that runs DeepSeek, and v0.2.24 refuses the architecture; `STRATA_UPDATE_CHECK=0` was set in every command and `strata update` was never run
- Strata answers one request at a time in arrival order: the queue adds about 7.7 s per waiting request, the mean first-token wait grows 11.0 s at 4, 25.8 at 8 and 113.5 at 32 on the 2.00 set and reaches 120.60 s at 32 at 512 tokens on the 2.25 set, so it is not a multi-user server
- VRAM headroom is 1,645 MiB (2.00) and 1,641 MiB (2.25); the engine plans its own expert split and offers no per-card control
- The 128-token single-stream maximum of the 2.25 set is 35.9 tok/s, 1.18x llama.cpp's 30.51 at `-t 16`, far below the reported 76.6; the external figure was not reproduced under WSL2 (E31-H113, Partially confirmed)

## Setup 2 - llama.cpp c1d3746, ISTA 2.25, two cards

Status: recorded - the many-user winner of reports 18-23 at 11.32 tok/s per request at 8; superseded by Setup 13 (13.3), Setup 16 (26.71), Setup 23 (28.80) and Setup 24 (27.63).

### Serve

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
/home/lab/src/llama.cpp/build/bin/llama-server \
  -m models/dsv41/ista225/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00006.gguf \
  -ngl 99 -fit off -fa on -ts 96,72 --n-cpu-moe 6 --no-op-offload -lm none \
  -c 131072 -b 2048 -ub 512 -np 32 -t 16 \
  --jinja --alias deepseek-v41-flash --host 127.0.0.1 --port 8080
```

### Measured

Measured 2026-12-04 on the PRO 6000 (nvidia-smi index 1, CUDA0) and the PRO 5000 (index 2, CUDA1); reports 18 and 19; hypothesis E31-H115 (Confirmed).

- Ready 174 s after launch; the log records `model loaded` at 2 min 51.71 s, 15 s more than the one-card load of 159 s (9.4 percent); 0 of 192 requests failed; the probes returned `4` and `2468`, and probe eval measured 35.9 and 41.4 tok/s over 22 and 23 completion tokens
- `-ts 96,72` normalizes to 24 of 41 layer units on CUDA0: blocks 0-23 on the PRO 6000 and blocks 24-39 plus the output layer on the PRO 5000, 91.57 GB against 63.19 GB of weight bytes, 59.2 and 40.8 percent
- `--n-cpu-moe 6` keeps the expert tensors of blocks 0-5 on the CPU, 21.02 GB; it loaded on the first attempt, so 4 and 2 were not tried; below 24 the flag applies only to blocks on CUDA0 and buys no GPU 2 headroom
- Fit check: 91.57 GB minus 21.02 GB of CPU experts plus 1.02 GB of KV and about 1.4 GB of buffers gives 72.97 GB against 69,596 MiB (72.98 GB) measured on GPU 1

Single stream at 128 completion tokens, three rounds:

| Round | TTFT s | Total s | tok/s |
|---:|---:|---:|---:|
| 1 | 2.290 | 5.421 | 23.61 |
| 2 | 0.084 | 3.132 | 40.87 |
| 3 | 0.075 | 3.153 | 40.59 |
| **Mean** | **0.816** | **3.902** | **35.02** |

Aggregate at 256 completion tokens, three rounds per level:

| Level | Requests | Agg max | Agg mean | Per-request mean | TTFT mean s |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 43.2 | 41.7 | 41.7 | 0.2 |
| 2 | 6 | 55.6 | 55.0 | 27.5 | 0.1 |
| 4 | 12 | 79.5 | 76.9 | 19.3 | 0.2 |
| 8 | 24 | 106.6 | 99.8 | 12.5 | 0.4 |
| 16 | 48 | 156.1 | 155.5 | 9.7 | 0.4 |
| 32 | 96 | 179.1 | 159.4 | 5.0 | 2.8 |

Aggregate at 512 completion tokens, three rounds per level (report 19):

| Level | Requests | Agg max | Agg mean | Per-request mean | TTFT mean s |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 39.3 | 35.7 | 35.74 | 0.76 |
| 2 | 6 | 53.1 | 51.0 | 25.52 | 0.66 |
| 4 | 12 | 75.5 | 75.3 | 18.84 | 0.20 |
| 8 | 24 | 94.9 | 90.5 | 11.32 | 1.12 |
| 16 | 48 | 113.5 | 112.2 | 7.01 | 0.54 |
| 32 | 96 | 141.4 | 140.6 | 4.40 | 0.81 |

- The pair beats the one-card bar on all four throughput metrics: single-stream maximum 40.87 against 30.51 (1.34x), mean 35.02 against 25.53 (1.37x), aggregate maximum 179.1 against 109.8 (1.63x) and aggregate mean 159.4 against 109.0 (1.46x); the 512-token half-rate point is 4 (per-request 18.84)
- The three level-32 rounds at 256 tokens measured 145.1, 179.1 and 154.1; the mean rises to 155.5 at level 16 and flattens
- Per-card VRAM sampled every 2 s, 171 samples: GPU 1 69,586 MiB after the probes and 69,596-69,598 during the sweep (71.1 percent); GPU 2 70,373 after the probes and 70,395-70,397 during (95.9 percent); after the stop 64 and 8,568 MiB
- GPU 2's server allocation is 61,793-61,795 MiB (64.79 GB), 4.5 GB above the 60.26 GB budget, with 3,020 MiB free; the host 8,602 MiB display reservation is 8.4 GiB (9.02 GB)

### Traps

- `-ts 96,72` divides layer indices, not bytes: the split is 59.2/40.8 percent of the weight bytes, not 57.1/42.9
- The PRO 5000 carries an 8,602 MiB host display reservation; WSL2's CUDA runtime does not see it, so the server allocated 4.5 GB over the 90-percent budget and held with 3.0 GiB free. Launch only when `nvidia-smi -i 2` reads under 1 GiB used
- The log warns that `layer 24 is assigned to device CUDA1 but fused DeepSeek V4 HC pre is assigned to device CUDA0`, so the fused pre op was disabled; warning only
- There is no GPU peer-to-peer under WSL2; the layer split needs none. Temperature and power were not sampled, and the 11-minute run does not settle the 30-minute thermal caution for the 300 W Max-Q
- The 2.25 set's 512-token aggregate and the pair's 512-token figures come from different sweeps than the one-card 256-token bar; the one-card single-stream bar ran at `-t 16` and its aggregate bar on the default 32 threads, while the pair ran `-t 16`

## Setup 3 - llama.cpp c1d3746, ISTA 2.00, one card

Status: recorded.

### Serve

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /home/lab/src/llama.cpp/build/bin/llama-server -m models/dsv41/ista200/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf -ngl 99 -fit off -fa on --n-cpu-moe 15 --no-op-offload -lm none -c 131072 -b 2048 -ub 512 -np 32 --jinja --alias deepseek-v41-flash --host 127.0.0.1 --port 8080
```

The `-t 16` runs appended `-t 16` to this command.

### Measured

Measured 2026-12-04 on the RTX PRO 6000 alone; report 10; hypothesis E31-H114 (Partially confirmed).

- Load: 113 s at default threads, 73 s at `-t 16`; the log records `model loaded` at 1 min 52.3 s and 1 min 8.5 s; both arithmetic probes passed; 0 of 189 failed in each sweep
- `--n-cpu-moe 15` was the first candidate that loaded; 20 and 12 were not tried because GPU 1 held 7,971 MiB free after load, less than the 9 GB that three more expert layers need at 3.0 GB each
- Split difference: this run moves 15 expert layers to the CPU against 20 for the 2.25 run, so its speed includes more GPU-resident experts as well as the smaller checkpoint, and the two effects are not separated by the trial

Single stream at 128 and 512 completion tokens (max / mean tok/s):

| Threads | 128 tokens | 128 TTFT mean s | 512 tokens | 512 TTFT mean s |
|---|---:|---:|---:|---:|
| 32 (default) | 32.1 / 27.3 | 1.175 | 33.2 / 32.7 | 0.159 |
| 16 | 31.7 / 26.5 | 1.379 | 32.2 / 31.7 | 0.154 |

- 128-token rounds: default 17.6 / 32.0 / 32.1 and `-t 16` 16.2 / 31.7 / 31.7; the default is 3.0 percent above `-t 16` on the mean
- 512-token rounds: default 32.2 / 32.7 / 33.2 and `-t 16` 31.1 / 31.9 / 32.2; the default is 3.2 percent above `-t 16` on the mean
- The 2.00 build's default 32 threads is at or slightly above `-t 16` at both lengths; the 2.25 build measured the opposite, with `-t 16` 10.5 percent above its 32-thread mean at 128 tokens

Aggregate at 256 completion tokens:

| Level | Requests | Agg max | Agg mean | Per-request mean | TTFT mean s |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 32.0 | 30.6 | 30.6 | 0.1 |
| 2 | 6 | 49.7 | 45.7 | 22.9 | 0.5 |
| 4 | 12 | 66.2 | 65.6 | 16.4 | 0.2 |
| 8 | 24 | 75.4 | 69.9 | 8.7 | 2.2 |
| 16 | 48 | 84.8 | 84.5 | 5.3 | 0.7 |
| 32 | 96 | 115.9 | 115.1 | 3.6 | 0.8 |

Aggregate at 512 completion tokens:

| Level | Requests | Agg max | Agg mean | Per-request mean | TTFT mean s |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 33.2 | 32.7 | 32.7 | 0.2 |
| 2 | 6 | 49.1 | 48.7 | 24.3 | 0.1 |
| 4 | 12 | 68.9 | 67.9 | 17.0 | 0.2 |
| 8 | 24 | 76.9 | 75.4 | 9.4 | 0.4 |
| 16 | 48 | 79.4 | 79.3 | 5.0 | 0.6 |
| 32 | 96 | 101.7 | 99.1 | 3.1 | 0.9 |

- Maximum aggregate 115.9 at 256 tokens (rounds 115.9, 115.1, 114.4) and 101.7 at 512 tokens (rounds 94.1, 101.7, 101.6)
- Half-rate point at 512 tokens: nominal 32.7, half 16.35, level 4 at 17.0; the `-np 64` extension was not run because level 32 at 512 tokens measured 3.1 tok/s per request
- VRAM: 89,916 MiB after load, 90,146 MiB after the 512 sweep, 7,741 MiB free of 97,887; the `-t 16` phase held 90,128 MiB steady across 36 samples
- Against the 2.25 set: 128-token maximum 1.20x and mean 1.18x; 256-token level 1 1.15x and 1.12x; 256 aggregate 1.06x; disk 248.83 GB against 265.82 GB (17.0 GB less); VRAM 90,146 against 80,775 MiB (9,371 MiB more)

### Traps

- Use the default 32 threads on this build: `-t 16` measured 3.0 and 3.2 percent lower on the mean at 128 and 512 tokens, so the 2.25-era result that pinned 16 threads does not carry over
- VRAM leaves 7,741 MiB free of 97,887; a second job that needs more than about 7.7 GB on GPU 1 means falling back to the 2.25 set at 80,775 MiB
- The publisher's 100.0 percent recovery for IQ2_XXS against 99.8 percent for IQ2_XS is not a measured difference; the 2.00 set converted to the NInfer artifact answered the fixed 60-item set at 60/60 = 100.0% against the hosted 60/60 (report 27), and no task-level check has run on the 2.25 set
- The split (15 against 20 expert layers) and the bit width change together in this comparison; report 10 does not separate them

## Setup 4 - llama.cpp c1d3746, ISTA 2.25, one card

Status: recorded.

### Serve

Link the Engram table as the sixth split once:

```bash
ln -sfn models/dsv41/ista225/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf \
  models/dsv41/ista225/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00006-of-00006.gguf
```

Then serve:

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /home/lab/src/llama.cpp/build/bin/llama-server -m models/dsv41/ista225/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00006.gguf -ngl 99 -fit off -fa on --n-cpu-moe 20 --no-op-offload -lm none -c 131072 -b 2048 -ub 512 -np 32 -t 16 --jinja --alias deepseek-v41-flash --host 127.0.0.1 --port 8080
```

- `-t 16` is the measured best thread count; the default of 32 is below it
- `--n-cpu-moe 20` moves 20 MoE layers to the CPU; it is the first candidate that loaded
- `-np 32` with `-c 131072` gives 32 slots at 4,096 tokens each (`n_ctx_slot = 4096`)
- There is no `--ple`: the Engram is the sixth split of `-m`

### Measured

Measured 2026-12-03 and 2026-12-04 on the RTX PRO 6000 alone; reports 08, 09 and 19; hypotheses E31-H114 (the 2.00 comparison) and E31-H113.

- Engine and rig: binary `/home/lab/src/llama.cpp/build/bin/llama-server`, version 1.1.0-dev (build 1, commit c1d3746), CUDA 13.2, `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=120` (sm_120), `GGML_CUDA_FA_ALL_QUANTS=ON`, `LLAMA_CURL=OFF`, built with the r9 CUDA source build; card RTX PRO 6000 Blackwell Max-Q Workstation Edition, 97,887 MiB, nvidia-smi index 1, `CUDA_VISIBLE_DEVICES=1`, WSL2 kernel 6.18.58.1-microsoft-standard-WSL2; host CPU Threadripper PRO 7975WX, 32 physical cores and 64 logical threads, which sets the meaning of the thread values below
- Load: launched 21:32:57 local time, `/health` returned ok 159 s later at 21:35:37; the log records `model loaded` at 2 min 38.4 s; VRAM held 80,774 MiB of 97,887 MiB after the bench, and 80,774-80,776 MiB over 303 samples at about 2 s during the sweep, without moving with concurrency

Single stream at 128 completion tokens, three rounds, temperature 0. Round 1 is cold prefill; rounds 2 and 3 reuse the prefix cache:

| Setting | Round 1 | Round 2 | Round 3 | Mean | Max | TTFT cold / warm s |
|---|---:|---:|---:|---:|---:|---|
| default (32 threads) | 16.0 | 26.5 | 26.8 | 23.1 | 26.8 | 3.467 / 0.115, 0.097 |
| `-t 16` | 16.90 | 29.17 | 30.51 | 25.53 | 30.51 | 3.441 / 0.133, 0.104 |

- TTFT is 0.1 s warm and 3.5 s cold: the cold round processes 488 prompt tokens at 141.73 tok/s
- `-t 16` gains 10.5 percent on the mean and 13.8 percent on the maximum over the default

Threads, one server load per row, the same three-round single-stream method:

| Threads | tok/s mean | tok/s max | TTFT mean s |
|---:|---:|---:|---:|
| 1 | 3.36 | 4.19 | 15.25 |
| 2 | 5.73 | 7.05 | 8.37 |
| 4 | 10.04 | 12.55 | 4.40 |
| 8 | 16.48 | 20.05 | 2.40 |
| 16 | 25.53 | 30.51 | 1.23 |
| 32 | 23.65 | 26.97 | 1.08 |
| 64 | 0.92 | 0.95 | 2.52 |
| 32 (default, no `-t`) | 23.1 | 26.8 | 1.23 |

- The curve rises through every doubling to 16 and falls after it; the knee is 16
- The 64 point is a floor under foreign load, not an idle-host measurement: the 1-minute load average was 66.53 mean, 40.25 minimum and 77.14 maximum over 91 samples, against its own 64 threads
- The 16-versus-32 gap is 1.9 tok/s of mean over six steady rounds (29.17 and 30.51 at 16, 26.90 and 26.97 at 32); a repeat is the check if the difference matters

Saturation at 256 completion tokens, measured on the server as it loaded, at the default 32 threads (no `-t`); the `-t 16` aggregate was not measured. Three rounds per level; level is the number of concurrent requests; aggregate tok/s is the round's completion tokens divided by the round's wall time, earliest request start to latest request end:

| Level | Requests | Agg max | Agg mean | Per-request mean | TTFT mean s |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 27.8 | 27.3 | 27.3 | 0.2 |
| 2 | 6 | 46.0 | 39.8 | 19.9 | 1.1 |
| 4 | 12 | 57.5 | 56.5 | 14.1 | 0.2 |
| 8 | 24 | 55.4 | 47.1 | 5.9 | 2.1 |
| 16 | 48 | 83.3 | 80.8 | 5.1 | 0.6 |
| 32 | 96 | 109.8 | 109.0 | 3.4 | 0.9 |

- 0 of 189 requests failed; all returned 256 completion tokens and a TTFT
- Maximum aggregate 109.8 tok/s at level 32; the three rounds measured 109.6, 109.8 and 107.7
- Per-request mean falls from 27.3 tok/s at level 1 to 3.4 tok/s at level 32
- The level-8 mean of 47.1 tok/s is below the level-4 mean of 56.5, so the mean curve is not monotonic

The 512-token columns of the same setup (report 19, 2026-12-04):

| Level | Agg max | Agg mean | Per-request mean | TTFT mean s |
|---:|---:|---:|---:|---:|
| 1 | 27.4 | 25.3 | 25.33 | 1.21 |
| 2 | 39.0 | 36.6 | 18.33 | 1.20 |
| 4 | 51.4 | 50.0 | 12.51 | 0.26 |
| 8 | 58.8 | 55.7 | 6.97 | 2.34 |
| 16 | 68.9 | 68.4 | 4.28 | 0.74 |
| 32 | 83.1 | 82.6 | 2.58 | 1.01 |

- 512-token aggregate maximum 83.1 and mean 82.6 at 32 requests; half-rate point 2 (per-request 18.33)
- Single-stream mean at 512 tokens 25.3, 25 percent of the 100 tok/s target

Comparison with the deleted UD-Q4_K_XL baseline and the external Strata report:

- The 2.25 set beat UD-Q4_K_XL 1.7-2.0x single stream and 2.0x aggregate at 2.5x less disk (265.82 against 661.99 GB, report 09), and the UD-Q4_K_XL files were deleted (report 08)
- Measured on this rig 2026-12-03, UD-Q4_K_XL at `--n-cpu-moe 30`: 16.2 max / 13.8 mean single stream and 54.7 max / 54.1 mean aggregate at 32 requests, 79,621 MiB VRAM; the 2.25 set measured 27.8 max / 27.3 mean at the 256-token level 1, about 1.7 times the maximum and 2.0 times the mean, and 109.8 / 109.0 aggregate, 2.0 times on both
- The same set on Strata 0.2.9, engine 0.1.55 and DSpark 0.65 on Windows 11 reports 76.6 tok/s short chat and 84.6 tok/s at 4K context on one RTX PRO 6000 (reported externally in issue #4816, read 2026-12-03; not measured here). The warm llama.cpp rounds at 26.5-26.8 tok/s are about 35 percent of the short-chat figure. The engines differ: Strata uses hot-expert profiles, llama.cpp moves 20 MoE layers to the CPU. The 109.8 tok/s aggregate covers 32 concurrent requests and is not comparable to a single-stream figure

### Traps

- **Engram must be shard 6** - llama.cpp opens `...-00006-of-00006.gguf` as part of `-m` because the split metadata declares six shards; the file is a symlink to the IQ4_NL Engram. Do not add `--ple`, which serves a separate Engram file for the UD-Q4_K_XL layout
- **Splits below 20 were not tried** - `--n-cpu-moe 20` is the first candidate that loaded; 15 and 12 are untested, and a smaller split moves more experts to the GPU and may not fit
- **Non-monotonic saturation** - the level-8 aggregate sits below level 4 (47.1 against 56.5 mean; 55.4 against 57.5 max); level 32 is the measured maximum, not a projection from level 16
- **Quality evidence is external** - the publisher's table reports IQ2_XS at 99.8% recovery on their benchmarks, and a task-level quality check at 2.25 bpw is still open; the arithmetic probes (4 and 2468) only show the set loads and computes

## Setup 5 - llama.cpp v1.1.1 b12977, ISTA 2.00 and 2.25, one card

Status: recorded - same speed as c1d3746 within 5 percent.

### Serve

The binary is the v1.1.1 CUDA 13.5 release build (commit `1579b02`, build b12977; binary archive 233,670,050 B and cudart archive 444,080,262 B, both sha256 equal to the GitHub API digest). The command is the c1d3746 command with the new binary; the flag set recorded in report 23:

```
-ngl 99 -fit off -fa on --n-cpu-moe 15 --no-op-offload -lm none -c 131072 -b 2048 -ub 512 -np 32 --jinja
```

on the 2.00 set, with `--n-cpu-moe 20` on the 2.25 set.

### Measured

Measured 2026-12-05 on the RTX PRO 6000 alone; report 23; hypothesis E31-H118 (Confirmed).

- Distance: 20 commits after c1d3746, none on the DeepSeek V4.1, Engram, DSpark, MTP or CUDA MoE path; every c1d3746 flag exists under the same name
- Ready 216 s on the 2.00 set against 113 s for c1d3746; 626 s on the 2.25 set because its shards were read from disk after the 2.00 set held the page cache
- Probes `4` and `2468` on both sets; 0 failed requests on both

| Set | 128 max / mean | 512 max / mean | 512 nominal | Agg max / mean at 32 | Half-rate at 512 | VRAM after load / at end |
|---|---:|---:|---:|---|---|---:|
| 2.00 | 34.19 / 23.85 | 33.5 / 33.0 | 33.01 | 97.0 / 95.1 | 2 (level 4 15.81 against a half of 16.50) | 89,916 / 90,130 MiB |
| 2.25 | 27.40 / 23.09 | 28.0 / 26.8 | 26.75 | 92.2 / 91.1 | 4 (level 4 13.47 against a half of 13.38) | 80,642 / 80,776 MiB |

- Against c1d3746: 2.00 nominal +0.9 percent, aggregate -4.6 / -4.0 percent; 2.25 nominal +5.6 percent, aggregate +11.0 / +10.3 percent
- The 2.00 128-token mean of 23.85 includes a cold first round at 3.56 tok/s; the two warm rounds measured 33.79 and 34.19
- Both readings sit inside the 5 percent bands of E31-H118, so the update is not worth taking on speed grounds; the half-rate points swap on margins under 4.2 percent and can move from run to run

### Traps

- The first 2.00 sweep ran beside another project's 32 busy loops on the 64-core host and its level-32 rounds fell to 96.3, 73.7 and 45.1 aggregate; the reported figures come from a rerun with no external loops (93.4, 94.8, 97.0), while levels 1-16 of the protocol sweep overlapped the start of that sequence from 15:32Z to 15:35:51Z
- No commit between c1d3746 and b12977 touches the DeepSeek V4.1 path, so a rebuild is not justified by the code; a prebuilt CUDA 13.5 tarball is the cheap optional A/B
- The 2.00 half-rate point at 512 tokens sits 4.2 percent from the line and the 2.25 point 0.7 percent, so these points are not stable across runs

## Setup 6 - llama.cpp c1d3746 + DSpark drafter, ISTA 2.25, one card

Status: recorded - the drafter pays 5-6 percent on 128-token single stream and costs 37 percent of aggregate throughput.

### Serve

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 llama-server \
  -m models/dsv41/ista225/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00006.gguf \
  -ngl 99 -fit off -fa on --n-cpu-moe 20 --no-op-offload -lm none \
  -c 131072 -b 2048 -ub 512 -np 32 --jinja --alias deepseek-v41-flash \
  --host 127.0.0.1 --port 8080 \
  -md models/dsv41/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf \
  -ngld 99 --spec-draft-n-max 3
```

The drafter is `models/dsv41/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf`, 7,976,914,240 bytes (7,607 MiB), Q8_0; it was archived at `/mnt/nas-shared/models/unsloth--DeepSeek-V4.1-Flash-1017-GGUF/` with sidecar, removed from the NAS on 2026-12-16, so re-download it from `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` at revision `dfcee0ec8d6b874c6663eca0fc55d90ab32534c8`. The engine auto-detects `draft-dflash` with implementation `draft-dspark`; `n_max=3, n_min=0, p_min=0.00, block_size=5, mask_token_id=128799, n_extract=3, sample_from_anchor=true, has_markov_context=false`. The cross-model speculation law lives in [Speculative decoding (shared)](../shared/speculative-decoding.md).

### Measured

Measured 2026-12-04 on the RTX PRO 6000 alone; report 22; hypothesis E31-H117 (Refuted).

Gate at 128 completion tokens, three rounds:

| Variant | Agg max | Agg mean | Warm mean, rounds 2-3 | Round values |
|---|---:|---:|---:|---|
| p-min 0.00, drafter and target on GPU 1 | 28.4 | 24.3 | 28.1 | 16.57 / 28.38 / 27.84 |
| p-min 0.75, drafter and target on GPU 1 | 25.1 | 21.0 | 25.0 | 12.84 / 25.11 / 24.96 |
| p-min 0.75, drafter on the PRO 5000 | 19.6 | 16.9 | 19.1 | 12.40 / 18.57 / 19.58 |

Single stream and aggregate:

| Completion tokens | Max | Mean | Mean TTFT s |
|---:|---:|---:|---:|
| 256 | 27.1 | 24.8 | 1.3 |
| 512 | 29.6 | 28.5 | 0.1 |

| Level | Requests | Agg max | Agg mean | Per-request mean | TTFT mean s |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 29.6 | 29.3 | 29.3 | 0.1 |
| 2 | 6 | 35.3 | 33.3 | 16.8 | 1.1 |
| 4 | 12 | 44.8 | 44.4 | 11.2 | 0.3 |
| 8 | 24 | 48.4 | 45.1 | 5.7 | 2.4 |
| 16 | 48 | 54.4 | 54.1 | 3.6 | 0.8 |
| 32 | 96 | 68.8 | 68.5 | 2.2 | 1.2 |

- Against the no-draft bar: 128 tokens 28.4 / 24.3 against 26.8 / 23.1 (+6 percent maximum, +5 percent mean); 256 tokens 27.1 / 24.8 dedicated against 27.8 / 27.3, and 29.6 / 29.3 warm at the sweep level; 512 tokens 29.6 / 28.5 with no 2.25 baseline; aggregate 68.8 / 68.5 at 32 requests against 109.8 / 109.0, a 37 percent loss
- Half-rate point 2 (per-request 16.77 against a nominal 29.30 and a half of 14.65)
- Acceptance: probes 0.714 (15 / 21); bench rounds 0.520 (77 / 148); p-min 0.75 rounds 0.808-0.833 (59-60 / 72-73); cross-GPU probes 0.765 and 1.000 (13 / 17 and 15 / 15)
- 0 of 195 requests failed across the three measured sets; every CSV error column is empty
- VRAM: 89,412 MiB after load and 89,452 after the sweep, 8,475 MiB free; the drafter adds 8,637 MiB over the no-draft steady state of 80,775 MiB; the cross-GPU variant held the target at 81,464-81,470 MiB and the drafter at 9,433-9,443 MiB on the PRO 5000
- Ready 395 s on the first ungated launch with a cold page cache, 241 s at p-min 0.75, 125 s cross-GPU, 101 s on the ungated relaunch

### Traps

- p-min 0.75 is not a fix: it raised acceptance from 0.520 to 0.808-0.833 but halved the drafted volume and lowered the accepted count, and throughput fell another 2.3 tok/s on the mean
- The cross-GPU placement costs another 4.1 tok/s on the mean at p-min 0.75, against the same-GPU p-min 0.75 variant; the placement cost and the p-min cost are not separated
- The drafter serves single-stream use only; under concurrency it costs 37 percent of aggregate throughput
- The 2.25 server leaves 17,112 MiB free, which is why the drafter fits on the same card; the 2.00 server leaves 7,741 MiB and the measured addition is 8,637 MiB, so no same-card fit exists there

## Setup 7 - llama.cpp c1d3746 + DSpark drafter, ISTA 2.00, two cards

Status: not recommended - the drafter lost at every length and on aggregate throughput.

### Serve

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
/home/lab/src/llama.cpp/build/bin/llama-server \
 -m models/dsv41/ista200/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf \
 -ngl 99 -fit off -fa on -sm none -mg 0 --n-cpu-moe 15 --no-op-offload -lm none \
 -c 131072 -b 2048 -ub 512 -np 32 --jinja --alias deepseek-v41-flash \
 --host 127.0.0.1 --port 8080 \
 -md models/dsv41/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf \
 -devd CUDA1 -ngld 99 --spec-draft-n-max 3
```

### Measured

Measured 2026-12-04 on the PRO 6000 (target, GPU 1) and the PRO 5000 (drafter, GPU 2); report 21; hypothesis E31-H116 (Refuted).

- Why two cards: GPU 1 held 7,741 MiB free against the 7,607 MiB drafter plus its context, so the drafter stayed on GPU 2; the first rung held for every run, with no fallback to `-ngld` 8 or 0

Gate at 128 completion tokens, three rounds:

| Configuration | Agg max | Agg mean | Per-request median | TTFT mean s | Round values |
|---|---:|---:|---:|---:|---|
| p-min 0.00 | 25.8 | 21.9 | 24.6 | 1.2 | 15.1 / 25.85 / 24.63 |
| p-min 0.75 | 23.4 | 19.6 | 23.0 | 1.4 | 12.59 / 23.37 / 22.98 |

| Completion tokens | Max | Mean | Mean TTFT s |
|---:|---:|---:|---:|
| 256 | 26.4 | 23.8 | 1.3 |
| 512 | 24.3 | 24.0 | 0.1 |

| Level | Requests | Agg max | Agg mean | Per-request mean | TTFT mean s |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 25.8 | 25.8 | 25.8 | 0.1 |
| 2 | 6 | 43.6 | 34.9 | 17.6 | 0.7 |
| 4 | 12 | 31.2 | 22.7 | 5.9 | 0.7 |
| 8 | 24 | 54.7 | 49.6 | 6.3 | 0.6 |
| 16 | 48 | 65.7 | 64.9 | 4.2 | 1.0 |
| 32 | 96 | 89.9 | 89.4 | 2.8 | 1.4 |

- Against the no-draft bar: 128 tokens 25.8 / 21.9 against 32.1 / 27.3, 20 percent lower on the mean and 6.3 / 5.4 tok/s below the 128 bar; 256 tokens 26.4 / 23.8 against 32.0 / 30.6; 512 tokens 24.3 / 24.0 against 33.2 / 32.7; aggregate 89.9 / 89.4 against 115.9 / 115.1
- The warm-round comparison is also negative: 25.2 against 32.1 at 128 and 26.0 against 30.6 at 256, so the cold first round explains only part of the 128 gap
- Acceptance stayed near 0.5: the ungated server generated 158-160 draft tokens for a 128-token reply and accepted 73-74, so 58 percent of the reply came from accepted drafts and 42 percent needed a target forward; across the 195 measured requests acceptance ranged 0.428 to 0.593, mean 0.499
- p-min 0.75 raised acceptance to 0.83-0.97 but attempted only 68 draft tokens, so accepted tokens fell from 73-74 to 60-66 and the mean fell another 2.3 tok/s
- The level-32 rounds measured 89.8 / 89.9 / 88.6; the curve is not monotonic (level 4 measured 22.7 mean against 34.9 at level 2; level 8 recovered to 49.6)
- Half-rate point 2 (per-request 17.6 against a nominal 25.8 and a half of 12.9)
- 0 of 195 requests failed; VRAM 90,552 MiB after load and 90,834 before the stop, 688 MiB above the no-draft server, plus 9,429-9,443 MiB on the PRO 5000; ready 297 s on the first cold launch, 170 s for the p-min 0.75 gate server, 75 s on the measurement relaunch

### Traps

- The drafter cannot share GPU 1 with the 2.00 target: the target leaves 7,741 MiB and the measured addition is 8,637 MiB
- Cross-GPU placement adds PCIe cost and measured 9,443 MiB on the PRO 5000; the placement stays up for the life of the server
- p-min 0.75 does not rescue the loss: acceptance rises but throughput falls
- Decision from report 21: serve the ISTA 2.00 build without the drafter and keep DSpark off this checkpoint on either build

## Setup 8 - llama.cpp c1d3746, Unsloth UD-Q4_K_XL, one card

Status: not recommended - 1.7-2.0x slower than the 2.25 set on single stream and 2.5x larger on disk; the files were deleted 2026-12-03.

### Serve

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /home/lab/src/llama.cpp/build/bin/llama-server -m models/dsv41/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf --ple models/dsv41/engram/DeepSeek-V4.1-Flash-1017-engram-Q6_K.gguf_file -ngl 99 -fit off -fa on --n-cpu-moe 30 --no-op-offload -lm none -c 131072 -b 2048 -ub 512 -np 32 --jinja --alias deepseek-v41-flash --host 127.0.0.1 --port 8080
```

The UD-Q4_K_XL shards and the Q6_K Engram are not on the NAS; re-acquire them from `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` at revision `dfcee0ec8d6b874c6663eca0fc55d90ab32534c8` to `models/dsv41/UD-Q4_K_XL/` and `models/dsv41/engram/` before serving.

### Measured

Measured 2026-12-03 on the RTX PRO 6000 alone; report 05; no ledger hypothesis (the trial predates the E31 series).

- Single stream at 128 completion tokens: 13.23 tok/s decode-only, one request; the same request measured 6.88 tok/s including prefill over 18.605 s client wall (488 prompt tokens; server timing prompt eval 8,981.08 ms, eval 9,597.77 ms for 128 tokens, total 18,578.86 ms)
- Single stream at 256 tokens, level 1 of the sweep: 16.2 max / 13.8 mean
- Aggregate at 32 requests, 256 tokens: 54.7 max / 54.1 mean; 0 of 189 requests failed
- VRAM 79,621 MiB of 97,887 MiB; `--n-cpu-moe 30` is the split that passed the probe, and 29 was the fallback arm but never ran
- Checkpoint: UD-Q4_K_XL, 9 shards, 500.71 GB / 466.32 GiB, plus the Q6_K Engram 161.28 GB / 150.21 GiB loaded with `--ple`; 661.99 GB / 616.53 GiB (661,992,375,265 bytes) on disk; no 2-bit tensor (40 expert layers are MXFP4, 288.78 GB from the split headers; dense tensors Q8_0 or higher)
- Load: 879 s (14 min 39 s) on the first successful load after the build; 582 s (9 min 42 s) on the sweep's second load, after the probe had read the model files; the log prints `model loaded` at 9 min 42.255 s
- Thermal snapshots: launch 37 C / 180 MHz / 13.68 W / 64 MiB; bench start 38 C / 2167 MHz / 67.72 W / 79,485 MiB; bench end 47 C / 480 MHz / 59.64 W / 79,625 MiB; after stop 43 C / 180 MHz / 19.82 W / 64 MiB

### Traps

- MXFP8 Engram is misread without `--ple`: Unsloth's default table is MXFP8 (202.76 GB), and mainline llama.cpp at b12233 and later reads MXFP8 as F8_E4M3 with wrong output; PR #33316 is open and not merged. This run loaded the Q6_K table with `--ple`
- `--no-op-offload` is on the serve command: issue #32367 reports garbage output on sm_120 with CUDA output-layer offload enabled; the campaign ran no without-flag control on this set, so the requirement is inherited from that report
- Context 131072 is the total slot pool: with `-np 32` the server reports 32 slots at 4,096 tokens each, so one request can use at most 4,096 tokens; run `-np 1` to give a single request the full 131072
- The set is 2.5 times the 2.25 set on disk; the local files were deleted 2026-12-03, the unsloth archive on the NAS held only the DSpark drafter and was removed on 2026-12-16, and `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` at revision `dfcee0ec8d6b874c6663eca0fc55d90ab32534c8` is the re-acquire source

## Setup 9 - ik_llama.cpp 4c44dea7, ISTA 2.00 and 2.25, one card

Status: not recommended - refuted at 4.05 / 3.67 tok/s under the protocol; the compressed cache overflows the card.

### Serve

Version: commit `4c44dea7` (2026-12-05), build 5380, CUDA 13.5, `CMAKE_CUDA_ARCHITECTURES=120a`, AVX-512. The command as recorded in report 23:

```
-ngl 99 -ot 'blk\.(0|...|14)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU' -fa on -op -1,0 --no-mmap -c 131072 -b 2048 -ub 512 -np 32 --jinja
```

The `-ot` list holds layers 0-14 on the 2.00 set, 0-19 on the 2.25 set and 0-20 on the 2.25 retry; `-op -1,0` and `--no-mmap` stand for mainline `--no-op-offload` and `-lm none`.

### Measured

Measured 2026-12-05 on the RTX PRO 6000 alone; report 23; hypothesis E31-H119 (Refuted).

| Set | CPU expert layers | 128 max / mean | VRAM MiB | Ready s | Outcome |
|---|---|---:|---:|---:|---|
| 2.00 | 0-14 | 4.62 / 4.05 | 97,400 (110,376 requested; about 13 GB in shared system memory) | 389 | probe pass; below the 19.1 skip threshold, sweep skipped |
| 2.00, `V41_SEPARATE=0` | 0-14 | 4.54 / 4.03 | 97,404 | - | diagnostic, same as the default builder |
| 2.00, `-np 1 -c 4096` | 0-14 | 35.19 / 29.59 | 88,784 | - | diagnostic outside the protocol; warm TTFT 0.14-0.18 s |
| 2.25 | 0-19 | 4.21 / 3.67 | 97,420 (100,380 requested; about 3 GB in shared system memory) | 486 | probe pass; below the 16.2 skip threshold, sweep skipped |
| 2.25 | 0-20 | 12.93 / 11.32 | 97,428 (96,910 requested) | 790 | probe pass; still below 16.2 |

- All runs answered `4` and `2468`; 0 of 3 requests failed on each
- Measured cause: ik sizes the DeepSeek V4.1 compressed cache for the full 131,072-token context in every one of the 32 slots, 14,337 MiB in total (14.04 MiB with one slot and a 4,096-token context); the 2.00 set requests 110,376 MiB and the 2.25 set 100,380 MiB on the 97,887 MiB card, WSL2 places the excess in shared system memory instead of failing, the GPU shows 100 percent SM and 0 percent memory controller load during decode, and every warm request pays a 3.2-3.4 s context-checkpoint restore before decoding
- Server-side decode: 5.30-5.33 tok/s on the 2.00 run, 4.73-4.78 on the 2.25 run, 19.16-19.96 on the layers 0-20 retry
- `--swa-compress` is refused with more than one slot (`--swa-compress supports a single sequence only`), so it is not in the command

### Traps

- The protocol layout (`-c 131072 -np 32`) is the failure: the per-slot compressed cache overflows the card and the decode falls to a memory-bound crawl
- The one-slot diagnostic at 35.19 / 29.59 is 9.6 / 8.4 percent above c1d3746 at 128 tokens, but still below the 37.6 tok/s confirmation band, and it does not measure the 512-token or aggregate behaviour
- The engine's V4.1 history matters: issue #2519 (NaN logits and illegal memory access with MXFP4 experts on sm_120) is open, and PR #3055 (loading the Unsloth `ple.*` Engram layout) is open; this trial used the ISTA sets and passed both probes
- A fitted 32-slot layout was not measured; it would remove the overflow but not the checkpoint restore

## Setup 10 - NInfer 2026-12-03.2, WaveCut IQ1_M, one card

Status: recorded - 1-bit build; bit width alone does not rule it out, and it scored 60/60 = 100.0% on the fixed 60-item set against the hosted 60/60 (report 27), inside E31-H142's 5-point confirmation band; the reference scores 100 percent, so the set cannot resolve drops under about 5 points.

### Serve

Version: `/home/lab/src/ninfer-all` master `5e19e3d5`, `ninfer-serve` 2026-12-03.2 built with nvcc 13.2.86 for `120a`. Plan 1 command as recorded in report 23:

```
ninfer-serve <backbone> --ngram-table <engram> --model-id deepseek-v4.1-flash --max-context 32768 --max-concurrency 32 --expert-residency host --expert-host-mib 109260
```

### Measured

Measured 2026-12-05 on the RTX PRO 6000 alone; report 23; hypothesis E31-H120 (Refuted).

- Ready 48 s; probes `4` and `2468`; 0 of 189 requests failed
- Single stream at 128 tokens: 31.62 max / 25.92 mean (cold round 1 at 16.81); at 512 tokens: 32.5 max / 31.4 mean, so the 512 nominal is 31.4 against c1d3746 32.7 (-4.0 percent)
- Aggregate at 32 requests, 512 tokens: 297.1 max / 280.9 mean, against 101.7 for llama.cpp c1d3746 on one card and 141.4 for the pair; the highest DeepSeek V4.1 aggregate measured on this rig
- Per-request means at levels 1 to 32: 31.35, 29.76, 26.85, 21.90, 12.31, 8.79; level 8 holds 70 percent of the nominal, so the half-rate point is 8
- VRAM: 29,014 MiB after load and 71,634 at the end of the 512 sweep; 109,249 MiB of experts pinned in host memory; the device expert cache grows during the run
- Against the publisher's RTX PRO 6000 figures: no drafter 50.8 short and 48.3 after 8,086 tokens against 31.4 here (-38.2 percent); the published host is a 600 W card on native Linux, this rig is the 300 W Max-Q under WSL2, where NInfer turns CUDA Graphs off for host experts; `--cuda-graph`, a fixed `--expert-cache-mib` and `--max-concurrency 1` were not tried

### Traps

- The artifact is IQ1_M experts with an IQ4_NL Engram table, a different quantization from the ISTA sets; the publisher's 98.7 percent recovery is for ISTA's own IQ1_M GGUF, and whether it carries over to WaveCut's repack is unchecked
- The fixed 60-item set scores 60/60 = 100.0% against the hosted 60/60 (report 27), inside E31-H142's 5-point confirmation band, so the two probes remain the per-server load check; the 1-bit rating alone does not rule the build out, and the reference's 100 percent ceiling leaves no headroom
- The 32-lane server pins 109,249 MiB of host memory for the experts; the card grows its expert cache during the run without a log line
- The publisher's 8K-context figure was not measured here

## Setup 11 - NInfer 2026-12-03.2 + DSpark drafter, WaveCut IQ1_M, one card

Status: recorded - 1-bit build; bit width alone does not rule it out, and it scored 60/60 = 100.0% on the fixed 60-item set against the hosted 60/60 (report 27), inside E31-H142's 5-point confirmation band; the reference scores 100 percent, so the set cannot resolve drops under about 5 points.

### Serve

Plan 2 command as recorded in report 23:

```
ninfer-serve <backbone> --ngram-table <engram> --model-id deepseek-v4.1-flash --max-context 32768 --max-concurrency 8 --expert-residency host --expert-host-mib 109260 --spec dspark --draft-tokens 3
```

The server refuses 32 lanes with the drafter (`a block drafter runs at most 8 requests at once`), so plan 2 ran at its maximum of 8 lanes.

### Measured

Measured 2026-12-05 on the RTX PRO 6000 alone; report 23; hypothesis E31-H120 (Refuted).

- Ready 35 s; probes `4` and `2468`; 24 of 189 requests failed, all at level 32 with HTTP 429 because 32 requests exceed the 8 lanes, so the level-32 aggregate covers 72 served requests
- Single stream at 128 tokens: 63.07 max / 49.38 mean, drafts accepted 71 of 89; at 512 tokens: 51.6 max / 50.8 mean, drafts accepted 274 of 375 (73.1 percent), so the 512 nominal is 50.8 against Strata 2.00's 59.2 (-14.2 percent)
- Aggregate at 32 requests, 512 tokens: 175.0 max / 171.0 mean, with peak aggregate 182.6 at level 8
- Half-rate point 1: level 2 falls to 24.79 tok/s per request, 2.4 percent below half of 50.81; level 16 and 32 queue behind the 8 lanes (TTFT 11.8 s and 24.2 s)
- Per-request means at 4 and 8 requests: 22.6 / 20.9 tok/s, mean first-token wait 2.1 s at 8 (working-comfort table of 2026-12-05; `tmp/workflows/deepseek-v41-others/ninfer.md`)
- VRAM: 24,928 MiB after load and 58,972 at the end of the sweep
- Against the publisher: DSpark 83.1 and 75.0 against 50.8 here (-38.9 percent); the drafter speedup is 1.62x here against 1.64x published
- The drafter is embedded in the engine; the artifact is the WaveCut IQ1_M backbone plus the WaveCut IQ4_NL Engram table

### Traps

- The drafter serves one decoding request at a time: from level 2 upward plan 2 is no faster than plan 1, and the half-rate point falls from (8, 512) to (1, 512)
- More than 8 lanes are refused with the drafter, and 32 requests produce HTTP 429s; the aggregate is not comparable to a 32-lane no-drafter run
- The 1-bit rating applies to the artifact and not to the drafter; bit width alone does not rule the build out, and the artifact scored 60/60 = 100.0% on the fixed 60-item set against the hosted 60/60 (report 27), inside E31-H142's 5-point confirmation band; the reference scores 100 percent, so the set cannot resolve drops under about 5 points

## Setup 12 - DeepSeek hosted API, reference

Status: recorded - reference row only, DeepSeek's hosted service, not a local option.

### Serve

No local serve command. The measurement used the hosted `deepseek-flash` model (DeepSeek's own API lists it as DeepSeek-V4.1-Flash with default reasoning effort high, `GET https://api.deepseek.com/models`), the bench script's built-in prompt, temperature 0, three requests per length, one at a time.

### Measured

Measured 2026-12-05 at 16:22 UTC; `logs/api-quick-2026-12-05.log`; no ledger hypothesis.

| Max tokens | incl-TTFT tok/s | Decode-only tok/s | TTFT s |
|---:|---:|---:|---:|
| 128 | 71.7 / 97.9 / 106.5 | 172.1 / 172.9 / 193.0 | 1.04 / 0.57 / 0.54 |
| 512 | 155.3 / 159.6 / 172.8 | 220.9 / 185.1 / 202.5 | 0.98 / 0.44 / 0.44 |

- Maximum / mean including the first-token wait: 106.5 / 92.0 tok/s at 128 tokens and 172.8 / 162.6 at 512 (working-comfort table, 2026-12-05)
- The 512-token mean is 2.75x Strata 2.00's 59.2 and 4.97x llama.cpp 2.00's 32.7
- Every streamed token was reasoning (`reasoning_chunks` equals `max_tokens`, `content_chunks` 0)

### Traps

- DeepSeek's own weights and precision, not a local build; the first-token wait includes network latency
- Single stream only, with no concurrency run; the figure is a reference for the 100 tok/s target, not a local option
- Its answers were not compared with any local build's answers

## Setup 13 - Strata 0.2.13, ISTA 2.00, two cards

Status: recorded - the best answer-preserving Strata result at 67.20 tok/s; the overall winners are Setup 15 and Setup 20 for one user and Setup 16 and Setup 23 for many users.

### Serve

```sh
env XDG_CONFIG_HOME=/home/lab/strata-dsv41/config STRATA_DATA_DIR=/home/lab/strata-dsv41/data STRATA_UPDATE_CHECK=0 \
  /home/lab/strata-dsv41/bin/strata launch --family deepseek41 --model IST-DAS-2.00bpw --gpu 1,2 \
  --vision off --context 128k --no-tui --yes --dspark on --set dspark-conf=0.5
```

The many-user launch adds `--parallel 8` to the same line. The one-card control (S0) is the Setup 1 launch with `--gpu 1`.

### Measured

Measured 2026-12-05 and 2026-12-06; report 25 lines 71-83 and 111-112, recipe block lines 188-191; stage record `tmp/workflows/deepseek-v41-maxperf/strata.md`; CSVs `logs/comfort-<ID>-l1-128.csv` and `logs/comfort-<ID>-l1-512.csv` for S0, T5-T8, S-tune, S-off and S-faster, `logs/comfort-S-best-sat512.csv`, `logs/comfort-T18-l48.csv` and `logs/comfort-T18-sat512.csv`, and `logs/comfort-T8-256.csv` for the 256-token reading.

Single stream at 512 completion tokens, three rounds:

| Trial | Change | 128 mean | 256 mean | 512 max | 512 mean | Decode-only | Drafts kept | Source |
|---|---|---:|---:|---:|---:|---:|---:|---|
| S0 | control: `--gpu 1`, as report 20 | 26.1 | - | 55.7 | 54.43 | 58.8 | 85.0% (642/755) | line 82 |
| T5 | `--gpu 1,2` | 45.7 | - | 64.7 | 62.20 | 67.3 | 83.3% (629/755) | line 78 |
| T6 | T5 + `--dspark on` | 46.5 | - | 64.6 | 62.41 | 67.6 | 83.3% (629/755) | line 77 |
| T7 | T6 + `--set dspark-block=3` | 46.3 | - | 63.0 | 61.19 | 66.2 | 86.9% (618/711) | line 80 |
| T8 | T6 + `--set dspark-conf=0.5` | 50.7 | 60.97 | 69.7 | 67.20 | 73.2 | 72.9% (751/1030) | line 75 |
| S-tune | T8 + `--tune quick` | 48.2 | - | 69.6 | 67.36 | 73.4 | 78.8% (734/932) | line 74 |
| S-off | T8 + `--dspark off` | 47.9 | - | 49.6 | 48.52 | 48.7 | none | line 83 |
| S-faster | T8 + `--speed faster` | 53.1 | - | 73.1 | 71.18 | 77.4 | 77.2% (769/996) | line 71 |

- T5's 62.20 sits on the E31-H122 refute line of 62.2, +5.07 percent over 59.2 and +14.3 percent over S0; T6 +0.3 percent over T5, T7 -2.0 percent over T6, T8 +7.7 percent over T6, S-tune +0.24 percent over T8, S-off -27.8 percent against T8 and S-faster +5.9 percent over T8
- The 256-token single-stream mean was measured for T8 only, on 2026-12-07: 60.97 tok/s, rows 56.79 / 62.97 / 63.14, three rounds (`logs/comfort-T8-256.csv`); it sits between T8's 128-token mean of 50.7 and its 512-token mean of 67.20
- S-faster starts with `--experts 5`, removes a routed expert per token and changes answers: recorded, never recommended, and not carried into the T18 sweep
- The engine put all 15,744 experts in VRAM on the two cards (5,376 + 10,368) with 0 on the CPU lane; T8 held 95,640 MiB on index 1 and 60,643 MiB on index 2
- S0's 128-token mean of 26.1 against 54.0 on 2026-12-04 comes from a 5.1 s first-token wait on the first request, later 0.9-1.9 s

Many users, 512 completion tokens, three rounds per level:

| Configuration | Level 4 per request | Level 8 per request | Wait at 8 s | Aggregate at 32 max / mean | Half-rate | Source |
|---|---:|---:|---:|---|---|---|
| T8 queue (S-best) | 34.8 | 19.8 | 31.8 | 52.2 / 50.8 | (4, 34.8) | report 25 line 112 |
| T8 + `--parallel 8` (T18) | 28.2 | 13.3 | 4.9 | 114.4 / 113.9 | (2, 42.4) | lines 76 and 111 |

- T18's screen measured 27.3 at 4 and 11.8 at 8 with a 4.9 s wait; its 512 single-stream mean is 65.89 (max 71.8, 128-token mean 61.9) and its sweep level 1 reads 71.29
- `--parallel 8` raises the 32-request aggregate mean from 50.8 to 113.9 and cuts the 8-request wait from 31.8 to 4.9 s, at a cost of 19.8 to 13.3 tok/s per request at 8

### Traps

- The stack is frozen at 0.2.13 with `strata-dsv41` 0.1.59; `STRATA_UPDATE_CHECK=0` is in every command and `strata update` is never run
- The S-best sweep and T18 ran under outside CPU load (S-best mean 37.7 and max 59.2 outside cores of 64; T18 mean 12.3 and max 55.0), so their high-concurrency rows are depressed
- The 2 percent tuner gate was not met, so no thorough run was made and the tuner's choices were restored away
- The CUDA free-memory figure from `llama-server --list-devices` did not reflect the engine's allocation under WSL2: it reported CUDA1 71,316 MiB free while nvidia-smi showed 60,643 MiB used on the PRO 5000

## Setup 14 - NInfer 2026-12-03.2, WaveCut IQ1_M 1.75, CUDA graphs, one card

Status: recorded - the CUDA-graphs step on the 1.75 build; Setup 15 supersedes it.

### Serve

T2 is the Setup 15 line without `--draft-experts 0`:

```sh
ninfer-serve $M175 --ngram-table $TBL --model-id deepseek-v4.1-flash --max-context 32768 --max-concurrency 8 \
  --expert-residency host --expert-host-mib 109260 --spec dspark --draft-tokens 3 --cuda-graph
```

### Measured

Measured 2026-12-06; report 25 line 62, recipe block lines 193-195; stage record `tmp/workflows/deepseek-v41-maxperf/ninfer.md`; CSVs `logs/comfort-N0-l1-128.csv`, `logs/comfort-N0-l1-512.csv`, `logs/comfort-T2-l1-128.csv`, `logs/comfort-T2-l1-512.csv`.

| Trial | Configuration | 128 mean | 512 max | 512 mean | Decode-only | Drafts kept | Gain |
|---|---|---:|---:|---:|---:|---:|---:|
| N0 | control: plan 2, automatic cache, no graphs | 42.46 | 46.49 | 44.67 | 44.92 | 73.1% (274/375) | -12.1% against 50.8 on 2026-12-05 |
| T2 | N0 + `--cuda-graph` | 73.00 | 83.18 | 82.34 | 83.08 | 73.1% (274/375) | +84.3% over N0 |

- The probes passed in both runs; T2 held 24,794 MiB on index 1
- T2 is the control for the draft-depth ladder and the draft-settings trials; its winner is Setup 15

### Traps

- The host was slower on 2026-12-06: N0 repeated report 23's plan 2 at 44.67 against 50.8, -12.1 percent, so every comparison in this round is same-day and against N0
- CUDA graphs hung in the two-card expert-parallel layout (T4, T17); the one-card graph runs are normal

## Setup 15 - NInfer 2026-12-03.2 + DSpark drafter, WaveCut IQ1_M 1.75, one card

Status: winner among the full, unpruned builds for one user, 85.50 tok/s at 512 tokens; the 1-bit build scored 60/60 = 100.0% on the fixed 60-item set against the hosted 60/60 (report 27), inside E31-H142's 5-point confirmation band; the reference scores 100 percent, so the set cannot resolve drops under about 5 points.

### Serve

```sh
ninfer-serve $M175 --ngram-table $TBL --model-id deepseek-v4.1-flash --max-context 32768 --max-concurrency 8 \
  --expert-residency host --expert-host-mib 109260 --spec dspark --draft-tokens 3 --draft-experts 0 --cuda-graph
```

### Measured

Measured 2026-12-06; report 25 lines 60 and 114, recipe block lines 193-195; stage record `tmp/workflows/deepseek-v41-maxperf/ninfer.md`; CSVs `logs/comfort-T12-l1-128.csv`, `logs/comfort-T12-l1-512.csv`, `logs/comfort-T12-256.csv`, `logs/comfort-N-single175-sat512.csv`.

| Reading | Value |
|---|---:|
| 512-token mean | 85.50 |
| 512-token max | 87.1 |
| 128-token mean | 74.73 |
| 256-token mean | 80.61 |
| Decode-only | 86.34 |
| Drafts kept | 72.9% (275/377) |
| VRAM after load, index 1 | 28,664 MiB |
| Gain over T2 | +3.8% |

- `--draft-experts 0` puts all 128 drafter experts on the GPU, the +3.8 percent over T2
- The 256-token mean was measured on 2026-12-07: 80.61 tok/s, rows 44.70 / 98.12 / 99.02 (`logs/comfort-T12-256.csv`); round 1 carries a 2.534 s first-token wait, rounds 2-3 read 0.045 and 0.044 s
- The full sweep (N-single175): 35.1 tok/s per request at 4, 26.03 at 8 with a 2.2 s wait, aggregate 234.5 max / 233.8 mean at 32; 72 of 96 served with 24 HTTP 429 at level 32; half-rate (4, 35.1)
- The 1-bit rating alone never rules the build out; the build scored 60/60 = 100.0% on the fixed 60-item set against the hosted 60/60, inside E31-H142's 5-point confirmation band (report 27); the reference scores 100 percent, so the set cannot resolve drops under about 5 points

### Traps

- The drafter serves at most 8 requests; level 32 refuses 24 requests with HTTP 429, so its aggregate covers 72 served requests and is not comparable to a 189-served run
- The fixed expert cache cannot be raised on this host; the automatic cache is the startup maximum (see Not measured or blocked)
- The publisher's 98.7 percent recovery is for ISTA's own IQ1_M GGUF, not this WaveCut repack; whether it carries over is unchecked

## Setup 16 - NInfer 2026-12-03.2, WaveCut IQ1_M 1.75, 32 lanes, one card

Status: winner among the full, unpruned builds for many users on the 32-request aggregate, 270.7 tok/s mean at 32 and 26.71 tok/s per request at 8; Setup 24 is ahead per request at 8 (27.63) and behind on aggregate (160.5). The 1-bit build scored 60/60 = 100.0% on the fixed 60-item set against the hosted 60/60 (report 27), inside E31-H142's 5-point confirmation band; the reference scores 100 percent, so the set cannot resolve drops under about 5 points.

### Serve

The Setup 15 line with `--max-concurrency 32` and without `--spec dspark`:

```sh
ninfer-serve $M175 --ngram-table $TBL --model-id deepseek-v4.1-flash --max-context 32768 --max-concurrency 32 \
  --expert-residency host --expert-host-mib 109260 --cuda-graph
```

### Measured

Measured 2026-12-06; report 25 line 104, recipe block lines 193-195; stage record `tmp/workflows/deepseek-v41-maxperf/ninfer.md`; CSVs `logs/comfort-N-multi175-sat512.csv`, `logs/comfort-T16-l48.csv`.

| Level | Requests | Aggregate max | Aggregate mean | Per-request mean | TTFT mean s |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 56.7 | 51.2 | 51.2 | 1.1 |
| 2 | 6 | 90.7 | 84.4 | 42.2 | 1.0 |
| 4 | 12 | 157.1 | 144.7 | 36.2 | 1.6 |
| 8 | 24 | 234.6 | 213.5 | 26.71 | 2.0 |
| 16 | 48 | 199.2 | 192.9 | 12.1 | 0.9 |
| 32 | 96 | 284.2 | 270.7 | 8.5 | 1.7 |

- 189 of 189 requests served; half-rate (8, 26.71) against the level-1 nominal 51.2
- The level 8 to 16 drop reproduces report 23's plan-1 shape; graphs raised levels 4-8 (36.2 against 26.8, 26.71 against 21.9) and left 16-32 unchanged

### Traps

- An earlier sweep ran under an external burst (load average 78.6), collapsed level 16 to 5.7 per request and is kept as `logs/comfort-N-multi175-sat512-contaminated.csv`; it is not the reading
- The build is 1 bit and scored 60/60 = 100.0% on the fixed 60-item set against the hosted 60/60 (report 27); bit width alone does not rule it out

## Setup 17 - NInfer 2026-12-03.2, WaveCut IQ1_M 1.75, many-user screens T14 and T16

Status: recorded - T14 is the no-graphs many-user baseline and T16 is the screen of Setup 16's configuration.

### Serve

T14 is the Setup 16 line without `--cuda-graph`:

```sh
ninfer-serve $M175 --ngram-table $TBL --model-id deepseek-v4.1-flash --max-context 32768 --max-concurrency 32 \
  --expert-residency host --expert-host-mib 109260
```

T16 is this line with `--cuda-graph`.

### Measured

Measured 2026-12-06; report 25 lines 81, 85, 105 and 110, recipe block lines 193-195; stage record `tmp/workflows/deepseek-v41-maxperf/ninfer.md`; CSVs `logs/comfort-T14-l1-128.csv`, `logs/comfort-T14-l1-512.csv`, `logs/comfort-T14-l48.csv`, `logs/comfort-T16-l1-128.csv`, `logs/comfort-T16-l1-512.csv`, `logs/comfort-T16-l48.csv`.

| Trial | Graphs | 128 mean | 512 max / mean | Per request at 4 | Per request at 8 | Wait at 8 s | Level-8 aggregate max / mean |
|---|---|---:|---|---:|---:|---:|---|
| T14 | off | 25.01 | 28.39 / 22.1 | 22.5 | 19.41 | 0.9 | 167.7 / 155.1 |
| T16 | on | 51.06 | 61.0 / 60.63 | 38.1 | 27.9 | 0.8 | 234.5 / 223.0 |

- T14's third 512-token round stalled at 51.2 s against 18 s for rounds 1 and 2; its reading is as measured
- T14 kept the automatic cache of 8,426 MiB (1,184 slots); T16 kept 8,364 MiB
- Graphs raise the level-8 per-request mean from 19.41 to 27.9 and the level-8 aggregate mean from 155.1 to 223.0

### Traps

- T14's start overlapped an external voice worker at 4.4 cores, gone by its end; level 8 still passed
- T14 is a many-user baseline, not a recommendation

## Setup 18 - NInfer 2026-12-03.2 + DSpark drafter, converted ISTA 2.00, one card

Status: recorded - the best 2-bit-class full-model result at 76.73 tok/s, above the E31-H134 confirmation bar of 65 tok/s and behind Setups 15 and 20.

### Serve

```sh
ninfer-serve $M200 --ngram-table $TBL --model-id deepseek-v4.1-flash --max-context 32768 --max-concurrency 8 \
  --expert-residency host --expert-host-mib 131072 --spec dspark --draft-tokens 3 --draft-experts 0 --cuda-graph
```

The artifact is the C0 conversion of the ISTA 2.00 GGUF set with the Unsloth DSpark Q8_0 drafter; the STQ variant (C1) is in Tested, no gain.

### Measured

Measured 2026-12-06; report 25 lines 67 and 106, recipe block lines 197-199; stage record `tmp/workflows/deepseek-v41-maxperf/ninfer.md`; CSVs `logs/comfort-T3-l1-128.csv`, `logs/comfort-T3-l1-512.csv`, `logs/comfort-T3-sat512.csv`.

| Reading | Value |
|---|---:|
| 512-token mean | 76.73 |
| 512-token max | 77.8 |
| 128-token mean | 62.6 |
| Drafts kept | 75.7% (289/382) |
| Gain over Strata same-day best | +14.2% |
| Cache | 3,984 MiB automatic; prompt chunks 1024; weights 13.4 GiB; free 4.28 GiB |

- The sweep: 32.6 tok/s per request at 4, 23.93 at 8 with a 2.7 s wait, 19.8 at 16 and 15.6 at 32; aggregate 209.3 max / 202.6 mean at 32; 72 of 96 served with 24 HTTP 429 at level 32; half-rate (2, 38.8)
- The explicit 64,000 MiB cache was refused (`needs 67747 MiB`); the automatic cache ran
- The engine accepted the WaveCut Engram table digest for the converted artifact

### Traps

- The drafter's 8-lane limit refuses level 32 (24 HTTP 429), so the 202.6 aggregate covers 72 served requests
- The 64,000 MiB cache in the plan does not load; the automatic cache is the ceiling

## Setup 19 - NInfer 2026-12-03.2, converted ISTA 2.00, 32 lanes - blocked

Status: not recommended - blocked: the 32-lane configuration does not load on this host.

### Serve

The Setup 18 line with `--max-concurrency 32`, without `--spec dspark`, and with `--expert-cache-mib 64000`:

```sh
ninfer-serve $M200 --ngram-table $TBL --model-id deepseek-v4.1-flash --max-context 32768 --max-concurrency 32 \
  --expert-residency host --expert-host-mib 131072 --expert-cache-mib 64000 --cuda-graph
```

### Measured

Attempted 2026-12-06; report 25 line 143 (E31-H135), recipe block lines 197-199; stage record `tmp/workflows/deepseek-v41-maxperf/ninfer.md`; no CSV.

- The 64,000 MiB cache was refused: `needs 67747 MiB`
- The automatic-cache retry was refused: `needs 3747 MiB beside 896 MiB for the growing caches and 320 MiB kept free`, with under 4,963 MiB free after the 32-lane state reservation
- The artifact itself is sound: T3 loads and answers on it; the E31-H135 bar of 12.4 tok/s per request at 8 and 155 tok/s aggregate at 32 is not measured

### Traps

- The 32-lane state reservation leaves under 4,963 MiB free; the 8-lane Setup 18 configuration loads on the same artifact

## Setup 20 - NInfer 2026-12-03.2 + DSpark drafter, WaveCut Coder IQ2_XXS, one card

Status: winner for single user - 114.05 tok/s mean at 512 tokens, 114 percent of the 100 tok/s target (legacy lower-context diagnostic at 32,768 context, measured before the maximum-context rule; not a current protocol result and not comparable like for like with the 1,048,576-context readings); the build is expert-pruned (192 of 384 routed experts a layer) and scored 60/60 = 100.0% on the fixed 60-item set against the hosted 60/60 (report 27); the reference scores 100 percent, so the set cannot resolve drops under about 5 points.

### Serve

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ninfer-serve $MC --ngram-table $TBL --model-id deepseek-v4.1-flash-coder \
  --max-context 32768 --max-concurrency 8 --expert-residency device --spec dspark
```

### Measured

Measured 2026-12-06; report 25 lines 58 and 109, recipe block lines 201-203; stage record `tmp/workflows/deepseek-v41-maxperf/coder.md`; CSVs `logs/comfort-K1-l1-128.csv`, `logs/comfort-K1-l1-512.csv`, `logs/comfort-K1-256.csv`, `logs/comfort-K1-sat512.csv`.

| Reading | Value |
|---|---:|
| 512-token mean | 114.05 |
| 512-token max | 115.43 |
| 128-token mean | 109.67 |
| 256-token mean | 111.84 |
| Decode-only | 114.86 |
| Drafts kept | 69.2% (286/413) |
| VRAM after load, index 1 | 75,338 MiB |

- The DSpark drafter runs at its default block of 5; the sweep: 44.5 tok/s per request at 4, 27.68 at 8 with a 0.45 s wait, 21.4 at 16 and 17.5 at 32; aggregate 230.3 max / 229.9 mean at 32; 72 of 96 served with 24 HTTP 429 at level 32; half-rate (2, 63.3)
- The 256-token mean was measured on 2026-12-07: 111.84 tok/s, rows 91.74 / 121.81 / 121.97 (`logs/comfort-K1-256.csv`); round 1 carries a 0.462 s first-token wait, rounds 2-3 read 0.030 s
- The two probes returned `4` and `2468`; the publisher's card reports SWE-bench Verified 77.00 and LiveCodeBench v6 88.57 against the release's 81.20 and 89.71 and recommends the unpruned releases for general use

### Traps

- Expert-pruned build: 60/60 = 100.0% on the fixed 60-item set against the hosted 60/60 (report 27), which covers 12 short code snippets and not general coding quality; the publisher recommends the unpruned releases for general use
- The drafter's 8-lane limit refuses level 32 with 24 HTTP 429
- The publisher's 173.4-175.9 tok/s figure is a 256-token code answer on a 600 W card, not comparable to the 512-token mean here

## Setup 21 - NInfer 2026-12-03.2 + DSpark drafter depth 4, WaveCut Coder IQ2_XXS, one card

Status: recorded - 0.4 percent below K1 at draft depth 4.

### Serve

The Setup 20 line with `--draft-tokens 4` appended:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ninfer-serve $MC --ngram-table $TBL --model-id deepseek-v4.1-flash-coder \
  --max-context 32768 --max-concurrency 8 --expert-residency device --spec dspark --draft-tokens 4
```

### Measured

Measured 2026-12-06; report 25 line 59, recipe block lines 201-203; stage record `tmp/workflows/deepseek-v41-maxperf/coder.md`; CSVs `logs/comfort-K1-dlo-l1-128.csv`, `logs/comfort-K1-dlo-l1-512.csv`.

- 512-token mean 113.56, max 114.18, 128-token mean 109.18, drafts kept 70.4% (285/405); -0.4 percent against K1
- The default block of 5 is the best depth measured; depth 6 is refused (Setup 22)

### Traps

- The 0.4 percent difference is inside the run-to-run resolution, so depth 5 stays the default

## Setup 22 - NInfer 2026-12-03.2 + DSpark drafter depth 6, WaveCut Coder IQ2_XXS - refused

Status: not recommended - refused at load; the drafter block of 5 is a hard maximum.

### Serve

The Setup 20 line with `--draft-tokens 6` appended:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ninfer-serve $MC --ngram-table $TBL --model-id deepseek-v4.1-flash-coder \
  --max-context 32768 --max-concurrency 8 --expert-residency device --spec dspark --draft-tokens 6
```

### Measured

Attempted 2026-12-06; report 25 line 147 (E31-H139), recipe block lines 201-203; stage record `tmp/workflows/deepseek-v41-maxperf/coder.md`; no CSV.

- The load reached `weights ready | 70.9 GiB | 10.7s`, then refused: `ERROR DeepSeek-V4.1: --spec dspark verifies 1 to 5 drafts a round (--draft-tokens), the drafter's block`
- Depth 5 is the maximum and the default

### Traps

- No depth above 5 exists; do not raise it

## Setup 23 - NInfer 2026-12-03.2, WaveCut Coder IQ2_XXS, 32 lanes, one card

Status: winner for many users - 28.80 tok/s per request at 8 with a 0.12 s wait and 291.9 tok/s mean aggregate at 32; these are legacy lower-context diagnostics at 32,768 context, measured before the maximum-context rule; not current protocol results and not comparable like for like with the 1,048,576-context readings; the same expert-pruned caveat applies.

### Serve

The Setup 20 line with `--max-concurrency 32` and without `--spec dspark`:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ninfer-serve $MC --ngram-table $TBL --model-id deepseek-v4.1-flash-coder \
  --max-context 32768 --max-concurrency 32 --expert-residency device
```

### Measured

Measured 2026-12-06; report 25 lines 61 and 102, recipe block lines 201-203; stage record `tmp/workflows/deepseek-v41-maxperf/coder.md`; CSVs `logs/comfort-K2-l1-128.csv`, `logs/comfort-K2-l1-512.csv`, `logs/comfort-K2-l48.csv`, `logs/comfort-K2-sat512.csv`.

| Level | Requests | Aggregate max | Aggregate mean | Per-request mean | TTFT mean s |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 83.4 | 83.1 | 83.1 | 0.033 |
| 2 | 6 | 127.8 | 127.6 | 63.8 | 0.040 |
| 4 | 12 | 181.9 | 181.1 | 45.3 | 0.064 |
| 8 | 24 | 231.3 | 230.3 | 28.80 | 0.122 |
| 16 | 48 | 235.1 | 226.7 | 14.2 | 0.629 |
| 32 | 96 | 299.4 | 291.9 | 9.1 | 0.953 |

- Single-stream reading 83.77 mean, max 83.86, 128-token mean 78.24
- 189 of 189 requests served, 0 HTTP 429; half-rate (4, 45.3)
- The curve is 83.1, 63.8, 45.3, 28.80, 14.2 and 9.1 tok/s per request from level 1 to 32; the aggregate rises at every level to 291.9 mean; against the E31-H140 bar of 40 tok/s at 8 and 450 at 32, the readings are 72 and 65 percent

### Traps

- Expert-pruned build with the same caveat as Setup 20
- The aggregate covers 189 served requests, unlike the drafter runs at 72

## Setup 24 - llama.cpp c1d3746, ISTA 2.00, two cards

Status: recorded - the best full-model per-request result at 8 before the Coder build, 27.63 tok/s.

### Serve

```sh
llama-server -m $G200 -ngl 99 -fit off -fa on -ts 96,72 --n-cpu-moe 0 --no-op-offload -lm none \
  -c 131072 -b 2048 -ub 512 -np 32 -t 16 --jinja --alias deepseek-v4.1-flash --host 127.0.0.1 --port 8080
```

### Measured

Measured 2026-12-06; report 25 lines 79 and 103, recipe block lines 205-207; stage record `tmp/workflows/deepseek-v41-maxperf/pair.md`; CSVs `logs/comfort-T15-l1-128.csv`, `logs/comfort-T15-l1-512.csv`, `logs/comfort-T15-l48.csv`, `logs/comfort-T15-sat512.csv`.

| Reading | Value |
|---|---:|
| 512-token mean | 62.07 |
| 512-token max | 62.73 |
| 128-token mean | 54.2 |
| Decode-only | 62.54 |
| Per request at 4 / 8 | 36.3 / 27.63 |
| Wait at 8 | 0.275 s |
| Aggregate at 32 max / mean | 164.6 / 160.5 |
| Half-rate | (4, 40.3) |

- 189 of 189 requests served; against the 2.25 pair (report 19): single stream +73.7 percent, level 4 +92.9 percent, level 8 +144.1 percent, aggregate at 32 +16.4 percent, wait at 8 0.275 s against 1.12 s
- The level-16 dip is 7.2 tok/s per request and 115.6 aggregate mean against 219.6 at 8 and 160.5 at 32; every request was served
- Ready 359 s cold

### Traps

- The level-16 dip is measured, not a failure; level 32 is the aggregate maximum
- No CPU experts (`--n-cpu-moe 0`); both cards are needed

## Setup 25 - llama.cpp c1d3746 + DSpark drafter, ISTA 2.00, two cards

Status: recorded - the pair's best single-stream configuration at 68.05 tok/s; it costs 32.6 percent of the 32-request aggregate, so Setup 24 stays the pair's many-user configuration.

### Serve

The Setup 24 line plus:

```sh
-md $DRAFT -devd CUDA0 -ngld 99 --spec-draft-n-cpu-moe 3 --spec-draft-n-max 3
```

### Measured

Measured 2026-12-06; report 25 lines 73 and 113, recipe block lines 205-207; stage record `tmp/workflows/deepseek-v41-maxperf/pair.md`; CSVs `logs/comfort-T19-l1-128.csv`, `logs/comfort-T19-l1-512.csv`, `logs/comfort-T19-l48.csv`, `logs/comfort-T19-sat512.csv`.

| Reading | Value |
|---|---:|
| 512-token mean | 68.05 |
| 512-token max | 69.03 |
| 128-token mean | 58.78 |
| Decode-only | 68.71 |
| Gain over Setup 24, single stream | +9.64% |
| Per request at 4 / 8 | 13.6 / 9.02 |
| Wait at 8 | 0.324 s |
| Aggregate at 32 max / mean | 111.0 / 110.5 |
| Aggregate loss against Setup 24 | 32.6% max / 31.2% mean |
| Half-rate | (2, 39.1) |

- 189 of 189 requests served; acceptance over 233 request lines 0.419 to 0.714, mean 0.491 (69,412 of 141,950)
- The level-32 round overlapped an external routing run at 51.6 cores for its last 21 s; a 52-core burst and a pytest exit came before the first request

### Traps

- The drafter trades the many-user readings for the single stream: 9.02 tok/s per request at 8 against Setup 24's 27.63, and 110.5 against 160.5 at 32
- The drafter sits on CUDA0 with 3 expert blocks on the CPU (`--spec-draft-n-cpu-moe 3`)

## Context windows - 256k and 512k on one and two cards, 2026-12-06

Status: recorded - every tested configuration retrieved the passkey on retry; NInfer 512k needs bf16 attention caches, and Strata ignores `--kv` for DeepSeek.

### Serve

The Setup 13 and Setup 15 lines with the context raised; report 26's Launch lines give C1, C3, C4 and C5 verbatim. The two-card 512k Strata line and the one-card 512k NInfer line:

```bash
env XDG_CONFIG_HOME=/home/lab/strata-dsv41/config STRATA_DATA_DIR=/home/lab/strata-dsv41/data STRATA_UPDATE_CHECK=0 /home/lab/strata-dsv41/bin/strata launch --family deepseek41 --model IST-DAS-2.00bpw --gpu 1,2 --vision off --context 524288 --kv q4_0 --no-tui --yes --dspark on --set dspark-conf=0.5

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ninfer-serve $M175 --ngram-table $TBL --model-id deepseek-v4.1-flash \
  --max-context 524288 --max-concurrency 1 --expert-residency host --expert-host-mib 109260 --spec dspark --draft-tokens 3 \
  --draft-experts 0 --cuda-graph --kv-capacity 524288 --kv-dtype bf16 --host 127.0.0.1 --port 8080
```

### Measured

Measured 2026-12-06; report 26; records `tmp/workflows/context-tests/C1r.md`, `C3r.md`, `C4r.md` and `C5b.md`; passkey probe one user message, key at 50 percent depth, temperature 0, `max_tokens` 1024, stream true.

| Configuration | Context | Request tokens | Passkey | First-token wait | Decode tok/s | Record |
|---|---:|---:|---|---:|---:|---|
| Strata Terminal 0.2.13.1, engine 0.1.59, ISTA 2.00, two cards, dspark on | 262,144 | 160,062 | correct | 87.5 s | 79.8 | C1r |
| Strata Terminal 0.2.13.1, engine 0.1.59, ISTA 2.00, one card, dspark on | 262,144 | 160,062 | correct | 70.7 s | 89.7 | C3r |
| Strata Terminal 0.2.13.1, engine 0.1.59, ISTA 2.00, two cards, dspark on | 524,288 | 320,052 | correct | 190.3 s | 72.8 | C4r |
| NInfer 2026-12-03.2, WaveCut IQ1_M 1.75, one card, bf16 KV | 524,288 | 320,052 | correct | 166.1 s | 98.7 | C5b |

- Loads: the three Strata loads were ready in 65.2-65.3 s with no out-of-memory error; two cards fit 256k and 512k with all 15,744 routed experts in VRAM, leaving 6,298 MiB free on the PRO 6000 and 792 MiB on the PRO 5000 at 512k; one card fit 256k with 10,101 of 15,744 experts in VRAM and 5,643 (48.6 GB) on the CPU lane, 550 MiB free; NInfer's 512k bf16 load was ready in 45.1 s with 28,812 MiB used on card 1
- NInfer refuses `--kv-dtype int8` for DeepSeek-V4.1 at startup: `DeepSeek-V4.1 keeps its attention caches in the release's FP8/FP4 codes, which its attention arithmetic defines (--kv-dtype bf16, the default, only)`. The bf16 retry (C5b) loaded and retrieved the key
- Strata Terminal 0.2.13.1 (build 0.1.59.1; engine `strata-dsv41` 0.1.59) ignores `--kv` for DeepSeek: the started lines carry no `--kv`, the launcher state JSONs carry no `kv` argument, the engine help lists no KV option, and `q4_0` is not passed through. The three Strata loads show the built-in cache format, and the 512k fit must not be credited to `q4_0`
- The first-pass requests ran `max_tokens` 32 and returned `status ok` with empty answers because generation stopped during reasoning; they stay in report 26 as history. The retry at `max_tokens` 1024 retrieved the passkey at every tested size, with `finish_reason` `stop` at 46-51 completion tokens
- Limits: one request per successful trial, a filler prompt of one repeated sentence, the key at 50 percent depth, and no repeats. The 512k two-card first pass overlapped 21.5 mean and 56.2 maximum outside cores of 64, so the 190.3 s retry reading is the cleaner 512k figure

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| DSpark drafter on the ISTA 2.25 set, one card | 128-token mean +5 percent (24.3 against 23.1) and maximum +6 percent; 512-token mean 28.5; aggregate at 32 requests fell 37 percent (68.8 / 68.5 against 109.8 / 109.0) | E31-H117 | Refuted |
| DSpark drafter on the ISTA 2.00 set, drafter on the PRO 5000 | 128-token mean 21.9 against 27.3 (-20 percent); aggregate 89.9 / 89.4 against 115.9 / 115.1; every set below its bar | E31-H116 | Refuted |
| ik_llama.cpp 4c44dea7 under the 32-slot protocol | 128-token mean 4.05 tok/s on the 2.00 set (-85.2 percent) and 3.67 on the 2.25 set (-84.1 percent); 11.32 with layers 0-20; measured cause the 14,337 MiB per-slot context cache overflowing the card | E31-H119 | Refuted |
| NInfer with the WaveCut IQ1_M artifact (report 23, no CUDA graphs) | 512-token mean 31.4 without the drafter, below the 35 tok/s refute line; 50.8 with the drafter, below Strata 2.00's 59.2 | E31-H120 | Refuted |
| Strata `--parallel 1` | Strata decodes one conversation at a time by default, so `--parallel 1` is the configuration already measured | E31-H124 | Dropped |
| NInfer `--draft-tokens` 1, 2, 4 and 5 (T2 control at 3) | 1 = 69.27 (-15.9 percent), 2 = 79.51 (-3.4 percent), 4 = 82.21 (-0.2 percent), 5 = 73.62 (-10.6 percent); depth 3 stays the best and depths 6 and 8 were not run | E31-H127 | Refuted |
| NInfer `--draft-experts 32` on T12 | 79.42 against 85.50, -7.1 percent; all 128 drafter experts on the GPU at `--draft-experts 0` is the winning setting | E31-H137 | Refuted (arm) |
| NInfer `--max-concurrency 1` with the drafter (T10) | 81.32 against 82.34, -1.2 percent; the cache rose to 3,688 MiB (518 slots) and the KV runtime fell to 32,768 tokens, but the single stream did not gain | E31-H130 | Refuted |
| NInfer `--draft-confidence 0.65` (T11) | 76.09 against 82.34, -7.6 percent; acceptance rose to 85.4 percent on fewer drafts | E31-H137 | Refuted (arm) |
| Strata `--tune quick` (S-tune) | 67.36 against 67.20, +0.24 percent, below the 2 percent line; the tuner took 356 s and its choices were restored | E31-H123 | Refuted |
| Strata `--dspark off` (S-off) | 48.52 against 67.20, -27.8 percent; decode-only 48.7 against 73.2, first-token wait 0.63 to 0.04 s | E31-H126 | Confirmed (loss) |
| Strata `--set dspark-block=3` (T7) | 61.19 against 62.41, -2.0 percent; block 5 stays | E31-H133 | Refuted (arm) |
| Converted 2.00 + STQ drafter (T3-stq, 3.58 GiB drafter) | 71.59 against 76.73, -6.7 percent; the freed 3.82 GiB did not raise the cache (3,822 against 3,984 MiB), the prompt chunk halved to 512 and acceptance fell to 72.4 from 75.7 percent | E31-H141 | Refuted |

## Under test

No hypothesis is under test. E31-H145 iq1m-vs-base-agentic reported on 2026-12-07 (report 29): the WaveCut IQ1_M 1.75-bit build on Setup 15 (262,144 context, one lane) passed 8 of 8 runs of jupyterlab-hello-anim under the DeepSeek Harness, each with reward 1 and 6 of 6 verifier checks and no infrastructure failure. The hosted full-precision arm ran no trial (HTTP 402, no credit) and was dropped by the Star Colonel, so the observed pass-rate gap is 0 percentage points or less for any hosted result, inside the 10-point confirmation band: Confirmed. It is one task repeated 8 times at default sampling, a ceiling result; one run is 12.5 points, and 8 of 8 is compatible with a true pass rate down to 68.8 percent, so a true gap of up to about 31 points, past the 25-point refutation line, is not excluded. The maximum-performance round completed; report 25 carries E31-H122 to E31-H141, and their outcomes are in the setup statuses and the tested and blocked tables.

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| vLLM + vllm-exl3, diffbot EXL3 3 bpw kit, TP2 on the PRO 6000 + PRO 5000 | Still blocked after the maximum-performance round: never answered a request under WSL2 on 2026-12-05, in four plan-1 attempts (loads 2,118 / 1,209 / 1,290 s, then profile-run failures). Three WSL2 causes, each reproduced in isolation: (1) cudart's `cudaGetDriverEntryPointByVersion` returns `cudaSuccess` but never writes `driverStatus` (cudart 13.0.96 and 13.5.37), so the FlashInfer CUTLASS MXFP8 GEMM fails with `Failed to initialize the TMA descriptor 999` - fixed by the `LD_PRELOAD` shim `cudart-status-fix.so`; (2) `cudaHostRegister` with Portable and Mapped gives a GPU alias that differs from the host address, and vllm-exl3 `_uva_alias` read the host-pinned cold-expert rows at the host address, an illegal memory access in the first EXL3 MoE layer - fixed by taking the alias from `cudaHostGetDevicePointer` in `_uva_alias` and in a PYTHONPATH copy of the kit's embedding hook (`DS41_EMBED_HOST=1`); (3) NCCL 2.29.7 segfaults at the first collective, and the Gloo backend's all-reduce cannot be captured in a CUDA graph (`cudaErrorStreamCaptureInvalidated`) - not fixed, so the CUDA-graph plans 1 and 3 cannot run and the eager plan 2 runs one sequence and cannot measure the 32-request aggregate. No CSV exists | E31-H121 (Blocked) |
| NInfer fixed expert cache (`--expert-cache-mib`, T1) | Refused at load: 72,000 MiB needs 75,612 MiB and the 70,000 MiB retry needs 73,612 MiB; `free 3.84 GiB` after startup, so the automatic cache is the WSL2 startup maximum | E31-H129 (Blocked) |
| NInfer two-card expert parallelism (T4, T17) | 54,000 MiB per card refused (`needs 55825` / `55815` MiB); the automatic per-card retry hung in expert delivery under CUDA graphs (`requested 1400` / `760`, `completed 0`, 120 s) and T17 returned 503 | E31-H136 (Blocked) |
| NInfer, WaveCut Coder IQ2_XXS (the Setup 20 build), PRO 6000 + PRO 5000, retried 2026-12-07 for ACC-DSV-28 | Refused at engine start in both allowed layouts, about 0.6 s each, before any weights loaded: `--devices 0,1` with device experts gave `DeepSeek-V4.1 runs on one device, or divides its routed experts over several with --tensor-parallel`; `--tensor-parallel --no-cuda-graph` with device experts gave `--tensor-parallel divides DeepSeek-V4.1's experts over the devices from host memory or the files (--expert-residency host\|disk), every device copying its misses (no --expert-dma-share or --expert-cpu-threads)`. The only two-card layout this build offers is the T4/T17 one with host or disk experts. No CSV; the one-card 114.05 (Setup 20) stands. Record `tmp/workflows/decisions/twocard.md` | E31-H136 (Blocked) |
| NInfer converted ISTA 2.00, 32 lanes, no drafter (T13) | 64,000 MiB cache refused (`needs 67747 MiB`); the automatic-cache retry refused (`needs 3747 MiB beside 896 MiB for the growing caches and 320 MiB kept free`, under 4,963 MiB free) | E31-H135 (Blocked) |
| NInfer `--lookup-ngram 4` beside `--spec dspark` (N-ng) | Refused at startup: `--spec dspark and --lookup-ngram exclude each other` | E31-H137 (that arm only; the hypothesis is Confirmed by `--draft-experts 0`) |
| llama.cpp on Unsloth UD-Q8_K_XL + Q6_K Engram | Only an estimate, 13.0 tok/s central (9.4-20.8); never served here; no ledger hypothesis | - |

## Sources

- Old recipe, absorbed into Setup 4: `tmp/workflows/recipes-per-model/before/skill-recipes/r15-deepseek-v4-flash-ista225.md`
- SOTA snapshot: `tmp/workflows/recipes-per-model/before/sota.md` (Pipeline, Performance, Limitations, Conclusions - the DeepSeek V4.1 sections)
- [Rig survey](../../../reports/research/deepseek-v41/01-rig-survey.md)
- [Checkpoints and quality](../../../reports/research/deepseek-v41/02-checkpoints-quality.md)
- [Fit analysis](../../../reports/research/deepseek-v41/03-fit-analysis.md)
- [Verification of rank 2](../../../reports/research/deepseek-v41/04-verify-rank2.md), [rank 3](../../../reports/research/deepseek-v41/04-verify-rank3.md), [rank 4](../../../reports/research/deepseek-v41/04-verify-rank4.md)
- [Saturation, UD-Q4_K_XL, 2026-12-03](../../../reports/research/deepseek-v41/05-saturation-2026-12-03.md)
- [Strata state, 2026-12-03](../../../reports/research/deepseek-v41/07-strata-2026-12-03.md)
- [Thread sweep, 2026-12-03](../../../reports/research/deepseek-v41/08-thread-sweep-2026-12-03.md)
- [ISTA 2.25 in llama.cpp, 2026-12-03](../../../reports/research/deepseek-v41/09-ista225-2026-12-03.md)
- [ISTA 2.00 in llama.cpp, 2026-12-04](../../../reports/research/deepseek-v41/10-ista200-2026-12-04.md)
- [Frozen Strata on ISTA 2.25, 2026-12-04](../../../reports/research/deepseek-v41/11-strata-ista225-2026-12-04.md)
- [Engines and two-GPU paths, 2026-12-04](../../../reports/research/deepseek-v41/12-engines-2026-12-04.md)
- [Alternatives, 2026-12-04](../../../reports/research/deepseek-v41/14-alternatives-2026-12-04.md)
- [EXL3 TP2, 2026-12-04](../../../reports/research/deepseek-v41/15-exl3-tp2-2026-12-04.md)
- [Light models, 2026-12-04](../../../reports/research/deepseek-v41/17-light-models-2026-12-04.md)
- [Two-card llama.cpp, 2026-12-04](../../../reports/research/deepseek-v41/18-twogpu-llamacpp-2026-12-04.md)
- [512-token saturation, 2026-12-04](../../../reports/research/deepseek-v41/19-sat512-2026-12-04.md)
- [Frozen Strata on ISTA 2.00, 2026-12-04](../../../reports/research/deepseek-v41/20-strata200-2026-12-04.md)
- [DSpark on ISTA 2.00, 2026-12-04](../../../reports/research/deepseek-v41/21-dspark-2026-12-04.md)
- [DSpark on ISTA 2.25, 2026-12-04](../../../reports/research/deepseek-v41/22-dspark225-2026-12-04.md)
- [Remaining one-card engines, 2026-12-05](../../../reports/research/deepseek-v41/23-others-2026-12-05.md)
- [Maximum performance, 2026-12-06](../../../reports/research/deepseek-v41/25-maxperf-2026-12-06.md)
- [Quality, 2026-12-06](../../../reports/research/deepseek-v41/27-quality-2026-12-06.md)
- [Context windows, 2026-12-06](../../../reports/research/deepseek-v41/26-context-2026-12-06.md)
- [Agentic task, 2026-12-07](../../../reports/research/deepseek-v41/29-agentic-2026-12-07.md)
- 256-token records: `tmp/workflows/single256/K1-256.md`, `T12-256.md`, `T8-256.md`, with `logs/comfort-K1-256.csv`, `logs/comfort-T12-256.csv` and `logs/comfort-T8-256.csv`
- Context-window records: `tmp/workflows/context-tests/C1r.md`, `C3r.md`, `C4r.md`, `C5b.md`
- Coder two-card retry, 2026-12-07: `tmp/workflows/decisions/twocard.md`, with `logs/twocard-coder-a1.log` and `logs/twocard-coder-a2.log`
- [Checkpoint refresh, 2026-12-03](../../../reports/research/deepseek-v41/refresh-2026-12-03/checkpoints.md)
- [Research note on DeepSeek V4.1 Flash](../../../references/%5Bresearch%5D%20DeepSeek%20V4.1%20Flash.md)
- [Hosted API log](../../../logs/api-quick-2026-12-05.log)
- Ledger: [quantized inference experiments](../../experiments/quantized-inference-experiments.md), series E31, hypotheses E31-H113 to E31-H145
