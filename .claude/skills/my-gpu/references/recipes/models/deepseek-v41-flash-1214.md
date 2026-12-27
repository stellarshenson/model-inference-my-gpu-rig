---
name: deepseek-v41-flash-1214
description: "Use when choosing DeepSeek V4.1 Flash-1214 (DeepSeek V4.1, 1214, the 1214 release, 763B MoE) for one user at 110.33 tok/s mean wall at 512 tokens at the maximum 1,048,576-token context, many users or multi-agent work at the maximum context, a near-1M-token prompt, or a coding run under DeepSeek Harness: NInfer-all 2026-12-15.1 with the WaveCut 1214 IQ2_XXS build cut to the Coder expert list (Setup 13 single stream with the 1214 DSpark drafter; Setup 14 many users, no drafter), RTX PRO 6000 alone, with Project Maya v1.2.19 Maya-XS on the RTX PRO 6000 + RTX PRO 5000 pair (Setup 12) second single stream; the 32,768-context numbers of Setups 6 and 8 are legacy lower-context diagnostics and vLLM, Strata and llama.cpp are blocked for 1214."
---

# DeepSeek V4.1 Flash-1214 on this rig

DeepSeek V4.1 Flash-1214 is DeepSeek's 1214 release of V4.1 Flash, published 2026-12-12 under the MIT license, with the 1017 architecture and configuration (763B total parameters, config.json identical to 1017). Measured here with NInfer-all 2026-12-15.1 on the RTX PRO 6000 alone. At the maximum 1,048,576-token context the local cut of the WaveCut IQ2_XXS NInfer-all build to the expert list of the 1017 Coder build (192 of 384 routed experts a layer, every expert on the card), with the embedded 1214 DSpark drafter at 5 drafts, is the single-stream setup (Setup 13): 110.33 tok/s mean wall at 512 completion tokens (rounds 88.20 / 121.61 / 121.18; mean decode 117.08; 1.56x Maya-XS's 70.67 at the same context) and 120.00 at 128 tokens, 57/60 on the fixed 60-item set, an answer `7391` to a 1,034,996-token prompt in 892.788 s (TTFT 892.395 s, prefill 1,153.21 tok/s, decode 109.41 tok/s). The same cut build without a drafter at 32 lanes with host experts (Setup 14) is the model's many-user setup: peak aggregate mean 269.61 tok/s at level 32 (32 lanes; 3.44x level 1; half-rate point level 2). Project Maya v1.2.19 with peasantsmith's Maya-XS build on the RTX PRO 6000 + RTX PRO 5000 pair (Setup 12) is second single stream at the same 1,048,576 context: 70.67 tok/s mean wall at 512 tokens and 76.42 at 128, 59/60 on the fixed set, an answer `7391` to the same 1,034,996-token prompt in 392.906 s with the faster prefill (2,624.8 tok/s against NInfer's 1,153.21 tok/s; NInfer has the faster decode, 109.41 against 69.7 tok/s), and two saturation ladders at 1,048,576: 74.13 tok/s mean aggregate peak at level 16 with half-rate point level 4 on the default config (parallel 1), and 144.78 tok/s at level 16 with half-rate point level 4 on the `--parallel 8` variant. The 32,768-context NInfer measurements of 2026-12-15 are legacy lower-context diagnostics, measured before the maximum-context rule: 117.40 tok/s at 512 tokens on the cut build (Setup 6), 2.9 percent above the 1017 single-user winner, [DeepSeek V4.1 Flash-1017](deepseek-v41-flash-1017.md) Setup 20 (114.05 at 32,768 context), 57/60 on the fixed set, and 28.93 tok/s per request at 8 requests and 278.9 tok/s mean aggregate at 32 on the same cut with 32 lanes and no drafter (Setup 8), against 1017 Setup 23's 28.80 and 291.9, so Setup 23 remains higher at 32 requests. On the full build (all 384 routed experts a layer, experts in pinned host memory) one user reads 74.77 tok/s on a fresh server and 98.60 after a warm-up at 4 and 8 requests with 3 drafts (Setup 9), and the coding harness passes 8 of 8 runs (Setup 5); the cut build also passes 8 of 8, with a median Harbor wall of 881.5 s against the full build's 701.5 s (Setup 11). Every 1017 number was measured on NInfer 2026-12-03.2 and every 1214 number on NInfer-all 2026-12-15.1 (423 or more commits later), so no difference between them can be attributed to the model alone. The engine survey at large context (E05-H25, Refuted) found Maya-XS and NInfer-all working at 1,048,576 and the three alternative engines blocked for 1214: vLLM 0.35.0rc1.dev648 has the DeepSeek V4.1 implementation and `DeepseekV41ForCausalLM` registry, but no loadable local Hugging Face checkpoint (only GGUF and `.ninfer` files), no GGUF loader for this model, a native repository of 510.31 GB (510,311,320,090 B) against 21.97-29.47 GB free disk, and 475.26 GiB of weights that exceed one card (95.6 GiB) and the pair (167.3 GiB); Strata is absent (`/home/lab/strata-dsv41` and the binary missing) with no 1214 pack local or on the NAS, and the frozen stack (Terminal 0.2.13 + `strata-dsv41` 0.1.59) is documented only for 1017 IST-DAS packs (248.83-265.82 GB); the llama.cpp vendor build (4fc4ec5) does not recognise GGUF architecture `deepseek41` and its DeepSeek-V4 loader accepts only compress ratios 0, 4 and 128 while the Maya-XS pack has 0, 1 and 2. Last changed: 2026-12-17.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Single user at the maximum 1,048,576-token context: one request at a time, single-stream mean at 512 completion tokens | NInfer-all 2026-12-15.1, the WaveCut 1214 IQ2_XXS build cut here to the 1017 Coder expert list (192 of 384 routed experts a layer), every expert on the card, 1214 DSpark drafter at 5 drafts, RTX PRO 6000 alone | 110.33 tok/s mean wall at 512 tokens (rounds 88.20 / 121.61 / 121.18; mean decode 117.08), 110.33 percent of the 100 tok/s target (above target); 120.00 at 128 tokens (119.77 / 119.87 / 120.36; mean decode 123.06); 57/60 on the fixed 60-item set; 1,034,996-token prompt answered `7391` in 892.788 s (TTFT 892.395 s, prefill 1,153.21 tok/s, decode 109.41 tok/s); 1.56x Maya-XS Setup 12's 70.67 at the same context; Setup 6's 117.40 at 32,768 is a legacy lower-context diagnostic (cross-context) | 100 tok/s; E05-H20 bar 100 Confirmed, below 90 Refuted; E05-H21 bar 54/60 or more | [Setup 13](#setup-13---ninfer-all-2026-12-151--1214-dspark-drafter-one-card-cut-build-1048576-context) |
| Multi-user and multi-agent at the maximum 1,048,576-token context: per-request speed and peak aggregate throughput as requests are added | NInfer-all 2026-12-15.1, the same cut build, no drafter, 32 lanes, experts in host memory, RTX PRO 6000 alone | peak aggregate mean 269.61 tok/s at level 32 (3.44x level-1 78.49; peak single round 275.89 at level 32 round 3), half-rate point level 2 (threshold 39.24 tok/s); per-request mean 78.49 / 60.54 / 38.90 / 26.99 / 12.87 / 8.43 at levels 1-32; TTFT mean 0.235 / 0.167 / 0.582 / 0.440 / 0.658 / 1.013 s; 189 of 189 served, 0 failed; against Maya-XS Setup 12 at the same context: `--parallel 8` peak 144.78 at level 16 (half-rate 4) and default peak 74.13 at level 16 (half-rate 4); Setup 8's 278.9 at 32,768 is a legacy lower-context diagnostic | E05-H23 bar: peak >= 1.5x level-1 met (3.44x), half-rate point >= 4 lanes not met (level 2), Refuted (null), 0/189 failed | [Setup 14](#setup-14---ninfer-all-2026-12-151-one-card-cut-build-many-users-at-1048576-context-host-experts-32-lanes) |
| Multi-agent - coding harness: one agent task under the DeepSeek Harness 0.1.5-rc.1 goal-round scaffold | NInfer-all 2026-12-15.1, the full build, 1214 DSpark at 5 drafts, 262,144-token context, one lane, experts in pinned host memory, RTX PRO 6000 alone | 8 of 8 runs of jupyterlab-hello-anim passed, each with reward 1 and 6 of 6 verifier checks; median 701.5 s Harbor wall per run; one task, harder tasks unmeasured; the cut build of Setup 6 also passes 8 of 8 with a median of 881.5 s (Setup 11) | 8 of 8 (E01-H5) | [Setup 5](#setup-5---ninfer-all-2026-12-151--1214-dspark-drafter-coding-harness-one-card) |
| Near-1M prompt at the maximum 1,048,576-token context: load at 1,048,576 and answer a prompt of about 1M tokens | NInfer-all 2026-12-15.1 cut build with the 1214 DSpark drafter (Setup 13) and Project Maya v1.2.19 Maya-XS on the RTX PRO 6000 + RTX PRO 5000 pair (Setup 12) | Setup 13: 1,034,996-token prompt answered `7391` (44 completion tokens, stop, wall 892.788 s, TTFT 892.395 s, prefill 1,153.21 tok/s, decode 109.41 tok/s); Setup 12: 1,034,996-token prompt answered `7391` (27 completion tokens, stop, wall 392.906 s, TTFT 392.533 s, prefill 2,624.8 tok/s, decode 69.7 tok/s); Maya-XS has the faster prefill, NInfer the faster decode | 1,048,576 context loaded and a prompt of at least 1,000,000 tokens answered without error; E05-H22 and E04-H17 Confirmed; E05-H19 Confirmed (ready 12 s, probes 4 and 2468); E04-H14 Refuted (70.67 below the 100 tok/s refutation line) | [Setup 13](#setup-13---ninfer-all-2026-12-151--1214-dspark-drafter-one-card-cut-build-1048576-context), [Setup 12](#setup-12---project-maya-v1219-deepseek-v41-flash-1214-maya-xs-rtx-pro-6000--rtx-pro-5000-pair-1048576-context) |
| Engine choice at large context: which engines serve DeepSeek V4.1 Flash-1214 at 1,048,576 | Maya-XS Setup 12 and NInfer-all Setups 13 and 14 work; vLLM 0.35.0rc1.dev648, Strata and the llama.cpp vendor build 4fc4ec5 are blocked | working: Maya-XS (two ladders, prompt, quality) and NInfer-all (single stream 110.33, many-user peak 269.61, prompt 7391); vLLM: no loadable local HF checkpoint, no GGUF loader, native repo 510.31 GB against 21.97-29.47 GB free disk, 475.26 GiB weights exceed one card (95.6 GiB) and the pair (167.3 GiB); Strata: stack and 1214 pack absent; llama.cpp: architecture `deepseek41` unknown, compress ratios 1 and 2 unsupported | E05-H25 bar: another engine serves at >= 524,288 tokens with both probes; Refuted (all three blocked) | [Engine survey at large context (E05-H25)](#engine-survey-at-large-context-e05-h25) |

Against the 1017 winners on this rig (1017 on NInfer 2026-12-03.2, 1214 on NInfer-all 2026-12-15.1):

| Workload | 1017 | 1214 | Difference |
|---|---|---|---|
| Single user, 512-token mean | 114.05 tok/s (1017 Setup 20: pruned Coder build, every expert on the card, 32,768 context) | 110.33 at the maximum 1,048,576 context (Setup 13); 117.40 at 32,768 context (Setup 6, legacy lower-context diagnostic) | at 1,048,576: 110.33 against 114.05 at 32,768 (cross-context); legacy 32,768 pair +2.9% |
| Single user, full build in host memory | 76.73 tok/s (1017 Setup 18: converted ISTA 2.00, 3 drafts) | 74.77 on a fresh server, 98.60 after a warm-up at 4 and 8 requests (Setup 9, 3 drafts, 32,768 context, legacy lower-context diagnostic) | -2.6% fresh, +28.5% warm |
| Many users, per request at 8 requests | 28.80 tok/s (1017 Setup 23, 32 lanes, 32,768 context) | 26.99 at 1,048,576 context (Setup 14, level 8); 28.93 at 32,768 context (Setup 8, 32 lanes, legacy lower-context diagnostic) | at 1,048,576: 26.99 against 28.80 at 32,768 (cross-context); legacy 32,768 pair +0.5% |
| Many users, mean aggregate at 32 requests | 291.9 tok/s, 299.4 maximum, 189 sweep requests served (1017 Setup 23, 32,768 context) | 269.61 at the maximum 1,048,576 context, 275.89 peak single round, 189 sweep requests served (Setup 14, level 32); 278.9, 290.9 maximum at 32,768 context (Setup 8, legacy lower-context diagnostic) | at 1,048,576: 269.61 against 291.9 at 32,768 (cross-context); legacy 32,768 pair -4.5% |
| Fixed 60-item set | 60/60 (1017 Setup 20 and Setup 18 builds, report 27) | 57/60 on the full build, 60/60 by value (Setup 4); 57/60 on the cut build at 32,768 context, 59/60 by value (Setup 6); 57/60 on the cut build at 1,048,576 context (Setup 13) | -5.0 points |
| Coding harness, jupyterlab-hello-anim | 8 of 8, median 386 s (1017 Setup 15: IQ1_M 1.75 build, 3 drafts) | 8 of 8, median 701.5 s (Setup 5); on the cut build 8 of 8, median 881.5 s (Setup 11) | same pass rate; Harbor wall +81.7% (Setup 5), +128.4% (Setup 11) |

The 1,048,576 rows are the protocol results; the 32,768-context rows are legacy lower-context diagnostics measured before the maximum-context rule, and any comparison between the two contexts is cross-context.

## Model

- **Release** - `deepseek-ai/DeepSeek-V4.1-Flash-1214` at revision `1589ebaad349c28fa53ee02584ff0b48c1728522`, published 2026-12-12, MIT; config.json identical to 1017; the release's encoder keeps control tokens only where the template writes them, and NInfer's DeepSeek frontend still renders the 1017 encoder's prompts (build model card lines 83-86)
- **WaveCut NInfer-all build** - `WaveCut/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-NInfer-all` at revision `d58408615ece8ee9efed045d8becadb8d5029a71`, fetched 2026-12-15; Atomic Chat's GSQ-RCO IQ2_XXS GGUF (`AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` revision `ba936ab8c9ed1702ff31a9425c25d002c1fb5de1`) repacked for NInfer-all; the publisher states it runs only on NInfer-all from commit `8b736a7a8` on (model card lines 57-58)
  - `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-ninfer-v3.ninfer` 147,464,226,048 B (137.34 GiB), sha256 `0c3ec64100d50204ae20ae89e593176dc595805d7cce175a26d6732bfb4e696f`
  - `...ninfer.conversion.json` 454,066 B, sha256 `91c6d6d27a8ba5fac22c931697546a96dfddf5c292da9392432cc43842a112ee`; `SHA256SUMS` 124 B; `README.md` 10,753 B; `LICENSE` 1,084 B; `NOTICE` 2,305 B; six files 147,464,694,380 B
  - Components: text with 384 routed experts a layer, 6 per token, 40 layers (IQ1_M in 60 of 120 banks, IQ2_XXS in 42, IQ2_XS in 18: 123.0 GiB of routed experts; shared experts Q5_K; attention Q8_0 and Q5_K); `dspark`, the release's 1214 DSpark drafter (DeepseekV41DSpark, 3 layers, block of 5, 128 routed experts, 3 per token, target layers 37-39, Q8_0 with MXFP4 routed experts); `vision` (BF16); the Engram table is not in the file
  - Local path `models/dsv41-1214/`; NAS `/mnt/nas-shared/models/WaveCut--DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-NInfer-all/` with sidecar `WaveCut--DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-NInfer-all.md`
- **One-card cut build** - no published 1214 build fits one 96 GB card (Hub search 2026-12-15 20:16Z: every NInfer, GGUF, EXL3 and NVFP4 1214 build keeps all 384 routed experts a layer, and the one pruned 1214 GGUF, `Blaze-Workshop/DeepSeek-V4.1-Flash-1214-Coder-GGUF`, is marked incomplete by its publisher; `tmp/workflows/deepseek-1214-faster/scout.json`, `build.json`), so the full WaveCut file was cut here to the 1017 Coder expert list
  - `DeepSeek-V4.1-Flash-1214-GSQ-RCO-CoderE192-IQ2_XXS-ninfer-v3.ninfer` 81,270,183,168 B (75.69 GiB), sha256 `6930b50de4c14df6d275d666d14b6dac85ca888f63585a2ad06d6c444fe8a57a`, artifact id `9e6e6b9811e547afae1603e09db7ff02`
  - Expert list: `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF` revision `54229d38d588a66d1c6cff08af7b281b9326c656`, file `expert-selection/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.kept-experts.json` (sha256 `e2f58383921b42390836f5d335dfcd5a18f31e4eec9c2335253e99fb9116003a`), the list of the 1017 Coder build of 1017 Setup 20, proven for all 40 layers against the WaveCut 1017 Coder file and the ISTA 1017 IQ2_XXS GGUF; in every layer each 1214 router row is nearest to the 1017 row of the same id (median cosine 0.995 to 0.998), so the expert ids carry over to 1214
  - Cut: `python3 -I tmp/workflows/deepseek-1214-faster/cut.py $M1214 <kept-experts.json> $M1214C <result.json>` (standard library only, 220 s); it changes `n_routed_experts` 384 to 192, the router rows and biases, the `gate_up` and `down` expert ranges and `vision/image_router_bias` of the 40 layers, the object offsets, `metadata.name` and the artifact id, and copies every other object byte for byte, the embedded 1214 DSpark drafter (its own 128 experts) included; its self-check reads every router row and bias and 4 experts a layer back against the source, and fails on a wrong expert index and a changed router row (negative tests); result `tmp/workflows/deepseek-1214-faster/cut-result.json`, log `logs/dsv41-1214f-cut.log`
  - Local path `models/dsv41-1214-onecard/`; NAS `/mnt/nas-shared/models/local--DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-onecard-NInfer-v3/` with sidecar `local--DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-onecard-NInfer-v3.md`; the NAS folder also holds `cut.py`, the expert list and `cut-result.json`
- **Maya-XS build** - `peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF` at revision `af3e71e8120a88709a64417421ca52f06da39882`, fetched 2026-12-16; 5 Maya-XS shards (`DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00001-of-00005.gguf` to `-00005-of-00005.gguf`, 278.1 GB) plus the DSpark drafter (`dspark/dspark-xs2.bin` 4,251,725,568 B, `dspark-xs2.json` 99,146 B) and the vision tower (`vision/vision.bin` 970,536,960 B, `vision.json` 19,786 B): 9 files, 283,345,878,680 B (283.35 GB decimal, 264 GiB), sha256 0 mismatches against the manifest (`tmp/workflows/deepseek-maya-1216/logs/model-sha256.log`, `SUMMARY files=9 mismatches=0`)
  - Components: IQ1_S routed experts (95.6 GB), Q6_K dense and n-gram tables (167.7 GB), IQ2_XXS (17.5 GB), BF16 (1.1 GB), F32 (0.5 GB), Q8_0 (1.0 GB): 48,795 tensors in 7 files, Engram 2 layers x 24 hash columns, the DSpark drafter (3 blocks mtp.0-2, 128 experts each), the vision tower; served text-only (`--no-vision`, config `--vision off`, `/health` `images false`)
  - Local path `models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS`, pack `Maya-XS/maya-ds4` (`ds4.txt`, `tensors.txt`, `engram.bin`, `expert-profile.bin`, `sources.json`, `vram-late.txt`, `tokenizer/`); refusal direction `models/refusal-directions/DeepSeek-V4.1-Flash-1214-refusal-direction.gguf` (21,024 B, sha256 `8fc102e92168faf0f72ec79012fe046d1ee4a31093f529302dc5efb5865f3f05`) loaded off by default from the same repository; local only, not archived to the NAS (no peasantsmith DeepSeek 1214 Maya archive under `/mnt/nas-shared/models`; the 1214 folders there are the three NInfer archives)
- **Engram table** - `WaveCut/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-NInfer-all` at revision `83afdf40b534e550c43ba15a50854c31f09d18fb`, fetched 2026-12-15
  - `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-ninfer-v3.ninfer` 110,940,717,600 B, sha256 `acfc764f4dfd7a56b853c21f7d3868dbd49f13fdda5d5d1e61560bba752bd590`; table digest `7deeffdb8df6c375fcffa8d0a43799063461dacc26b58b76fcdb2343c267407e`, the digest the build's `engram` description names; six files 110,940,729,687 B
  - The 1214 build refuses the 1017 table (digest `36ee7d378c25f61acf794b78a404eb4946b5233531f37f1024033bbd5f6b41a5`); each model reads only its own release's table
  - Local path `models/dsv41-1214/engram/`; NAS `/mnt/nas-shared/models/WaveCut--DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-NInfer-all/` with sidecar `WaveCut--DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-NInfer-all.md`
- **Drafter** - the build's embedded `dspark` component, loaded with `--spec dspark`; the separate `WaveCut/DeepSeek-V4.1-Flash-1214-GGUF` drafter file is its conversion source and is not needed to serve, so it was not downloaded
- **Download and checks** - huggingface_hub 2.7.0 with hf_xet 1.8.2, 258,405,424,067 B in 4,462.2 s of transfer (57.9 MB/s), 2026-12-15; every file checked against the Hub size at the revision, the two `.ninfer` files by full sha256 against `SHA256SUMS` and the Hub LFS sha256, the small files by git blob id (`tmp/workflows/deepseek-1214/download-result.json`, `logs/dsv41-1214-download.log`)
- **NAS archive** - both folders copied in 1 GiB dd chunks and verified by size and the sha256 of the first and last 64 MiB of every file with direct reads (PASS 2026-12-15T18:45:56Z and 18:53:16Z, `tmp/workflows/deepseek-1214/nas-archive.json`); re-verified at 2026-12-15T21:55:25Z, the fastest of three 4 MiB direct reads 40-344 ms across the files, no `.partial` file, every edge hash equal (`tmp/workflows/deepseek-1214/nas-reverify.json`); rows in `/mnt/nas-shared/models/INDEX.md`
- **Engine** - NInfer-all release 2026-12-15.1 (commit `f65701483edaf8ffe96d5559e36da4a7885a030d`), asset `ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f65701483eda.tar.zst.001` (616,488,888 B, sha256 `35c251d3d36614eda2cc783c130d287e938f73f1e11635594cb098a3e77346b5`, OK against the release's `SHA256SUMS-ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f65701483eda.txt`), CUDA 13.4 (nvcc V13.4.92), architectures 75 80 86 89 120a; `ninfer-serve --version` prints `ninfer-serve 2026-12-15.1+f657014`; help in `tmp/workflows/deepseek-1214/runs/engine-help.txt`, flag lines in `runs/engine-flags.txt`
- **Variables** used in the serve lines:
  - `NI` = `vendor/ninfer-all-2026-12-15.1/unpacked/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f65701483eda/ninfer-serve`
  - `M1214` = `models/dsv41-1214/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-ninfer-v3.ninfer`
  - `M1214C` = `models/dsv41-1214-onecard/DeepSeek-V4.1-Flash-1214-GSQ-RCO-CoderE192-IQ2_XXS-ninfer-v3.ninfer`
  - `TBL1214` = `models/dsv41-1214/engram/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-ninfer-v3.ninfer`
  - `B` = `python3 -B src/scripts/bench_saturation.py --base-url http://127.0.0.1:8080 --model deepseek-v4.1-flash-1214 --repeats 3`
- **License** - MIT (model card front matter and LICENSE of both repositories)
- **Published quality** - Atomic Chat measured its GGUF with llama.cpp against the release (native MXFP4 experts, BF16 dense weights): perplexity 2.854 against 2.515 and 85.2% top-1 agreement on neutral text, 2.093 against 1.896 and 90.3% on code, 12 windows of 4,096 tokens (build model card lines 78-81); publisher's figures, not measured here. Artificial Analysis page read 2026-12-27 (Intelligence Index v5.1.1, effort max): 40 (high 37), with AA-Briefcase v1.1 1632, AutomationBench-AA v1.5 75.8%, Terminal-Bench 4.1 55.6%, Terminal-Bench-Science 0.1 41.4%, FrontierCode-AA 2.0 28.4%, FrontierPhysics 3.1%, GDP.pdf v1.1 38.8%, HLE-Diamond 33.1%, MLCR-AA 32.2%, CritPt v2 Hard Subset 42.0%, AA-Omniscience v1.1 accuracy 38.77% and non-hallucination rate 35.82%, output speed 213 tok/s (hardware not named).

Install the engine:

```sh
V=vendor/ninfer-all-2026-12-15.1; mkdir -p $V/dl $V/unpacked
cd $V/dl && curl -fL -C - -O https://github.com/iamwavecut/ninfer-all/releases/download/2026-12-15.1/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f65701483eda.tar.zst.001 \
  && curl -fL -O https://github.com/iamwavecut/ninfer-all/releases/download/2026-12-15.1/SHA256SUMS-ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f65701483eda.txt \
  && sha256sum -c --ignore-missing SHA256SUMS-ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f65701483eda.txt
zstd -dc ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f65701483eda.tar.zst.001 | tar -x -C ../unpacked
```

## Setup 1 - NInfer-all 2026-12-15.1 + 1214 DSpark drafter, full IQ2_XXS build, one card

Status: not recommended - 61.00 tok/s mean at 512 tokens at 32,768 context (legacy lower-context diagnostic), 61 percent of the 100 tok/s target; the same build at 3 drafts (Setup 9) reads 74.77 on a fresh server and 98.60 after a warm-up, and at the maximum 1,048,576 context the cut build (Setup 13, 110.33 at 512) is a level-1 single-stream reading with an incomplete protocol measurement because no 512-token saturation ladder was measured on its serve line, and the Setup 14 ladder is the separate many-user configuration (Setup 6's 117.40 at 32,768 is a legacy lower-context diagnostic); below 1017 Setup 20 (114.05) and 1017 Setup 18 (76.73), both on NInfer 2026-12-03.2. E01-H1 Refuted.

### Serve

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $NI $M1214 --ngram-table $TBL1214 --model-id deepseek-v4.1-flash-1214 \
  --max-context 32768 --max-concurrency 8 --expert-residency host --expert-host-mib 131072 --spec dspark --draft-experts 0 \
  --cuda-graph --host 127.0.0.1 --port 8080
```

The flags are 1017 Setup 18's with two changes: `--expert-residency host` against Setup 20's `device`, because 123.0 GiB of routed experts do not fit one card (NInfer-all `docs/deepseek-v41.md` line 420 at `f6570148`), and `--draft-tokens` left unset, the drafter's block of 5 (Setup 20), against Setup 18's 3; every flag is in the 2026-12-15.1 help (`runs/engine-flags.txt`). The engine logs `DSpark speculative decoding, up to 5 drafts a round while their confidence is at least 0.50, one decoding request at a time, every expert on the GPU`.

Benchmark, as 1017 Setup 20 (probes first, then the level-1 runs and the sweep):

```sh
python3 -B tmp/workflows/deepseek-v41-others/ninfer-probe.py deepseek-v4.1-flash-1214
$B --levels 1 --max-tokens 128 --timeout 1200 --csv-out a5-l1-128.csv --md-out a5-l1-128.md
$B --levels 1 --max-tokens 512 --timeout 2400 --csv-out a5-l1-512.csv --md-out a5-l1-512.md
$B --levels 1 --max-tokens 256 --timeout 1200 --csv-out a5-256.csv --md-out a5-256.md
$B --levels 1,2,4,8,16,32 --max-tokens 512 --timeout 2400 --csv-out a5-sat512.csv --md-out a5-sat512.md
```

### Measured

Measured 2026-12-15 (arm a5, 18:53-19:05Z); E01-H1; checkpoint `tmp/workflows/deepseek-1214/single.json`; CSVs `tmp/workflows/deepseek-1214/runs/a/a5-l1-128.csv`, `a5-l1-512.csv`, `a5-256.csv`, `a5-sat512.csv`; server log `logs/dsv41-1214-a5.log`.

| Reading | Value |
|---|---:|
| 512-token mean | 61.00 (rounds 54.69 / 62.85 / 65.46) |
| 512-token max | 65.46 |
| 128-token mean | 53.13 (17.91 / 68.34 / 73.13; round 1 first-token wait 3.937 s) |
| 256-token mean | 60.34 (53.25 / 65.60 / 62.18) |
| Decode-only at 512 | 61.64 |
| First-token wait at 512, mean | 0.088 s |
| Drafts accepted | 67.0% (304/454) in each 512-token request; 69.1% (221/320) over the three 128-token requests |
| VRAM, index 1 | 27,234 MiB after load; 38,580 MiB after the level-1 runs |
| Placement | pinned expert sources 125,955 MiB; expert cache 3,984 MiB (485 slots); free 4.28 GiB after startup |
| Load | ready 97.1 s after launch; 136.4 GiB of weights in 75.6 s at 1.80 GiB/s; Engram table digest accepted |

Sweep at 512 tokens:

| Level | Requests | Failed | Aggregate max | Aggregate mean | Per-request mean | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 55.5 | 53.2 | 53.24 | 0.153 |
| 2 | 6 | 0 | 65.3 | 57.3 | 28.67 | 1.266 |
| 4 | 12 | 0 | 113.9 | 97.1 | 24.3 | 2.1 |
| 8 | 24 | 0 | 188.6 | 164.5 | 20.59 | 2.679 |
| 16 | 48 | 0 | 203.5 | 199.2 | 18.67 | 10.456 |
| 32 | 96 | 24 | 203.6 | 199.0 | 15.26 | 20.639 |

- Against 1017 Setup 18 (76.73 at 3 drafts) the 512-token mean is 20.5 percent lower and against 1017 Setup 20 (114.05) 46.5 percent lower; the engine, the build, the drafter and, against Setup 18, the draft depth differ
- The three identical 512-token requests decoded at 55.1, 63.4 and 66.0 tok/s by the server log with identical draft counts, so the spread is decode speed, not drafting
- The 128-, 512- and 256-token runs and the sweep ran in one server life (launch 18:53:12Z, stop 19:05:20Z, `a5-driver.log`), the 256-token run between the 512-token run and the sweep; 1017 Setup 20 ran its 128- and 512-token runs and its sweep in one server life and its 256-token run (111.84) on a fresh server started 2026-12-06 23:59:47 CET (`logs/comfort-K1-256.log`), so the 256-token reading and the cache state of the sweep are not like-for-like with Setup 20
- Host: no jev_block_scorer process; load average 40.45 at the start of the 128-token run and 60.73 after the 256-token run, most of it the server's own threads (ninfer-serve at 613 to 2,724 percent CPU); host memory in use rose by 130,656 MiB at load

### Traps

- The drafter serves at most 8 requests; level 32 refuses 24 requests with HTTP 429, so its aggregate covers 72 served requests
- The device expert cache starts from NInfer's built-in routing profile, which was counted on 1017 and ranks 1214's experts less well (NInfer-all `docs/deepseek-v41.md` lines 326-328 at `f6570148`); `--draft-experts 0` keeps all 128 drafter experts on the card and avoids the drafter ranking
- The first 128-token round carries a 3.9 s first-token wait; read the 512-token mean as the score

## Setup 2 - NInfer-all 2026-12-15.1 + 1214 DSpark drafter, full IQ2_XXS build, two cards

Status: not recommended - device residency over two cards is refused, the tensor-parallel layout with CUDA graphs completes 0 requests, and without graphs at 32,768 context (legacy lower-context diagnostic, measured before the maximum-context rule; not a current protocol result and not comparable like for like with the 1,048,576-context readings) it decodes 34.52 tok/s, 43.4 percent below Setup 1. E01-H2 Refuted.

### Serve

Device residency over cards 1 and 2 (b-dev, confirmation launch):

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 $NI $M1214 --ngram-table $TBL1214 --model-id deepseek-v4.1-flash-1214 \
  --max-context 32768 --max-concurrency 8 --expert-residency device --spec dspark --devices 0,1 --host 127.0.0.1 --port 8080
```

Tensor parallel with host experts and CUDA graphs (b-tp):

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 $NI $M1214 --ngram-table $TBL1214 --model-id deepseek-v4.1-flash-1214 \
  --max-context 32768 --max-concurrency 8 --expert-residency host --expert-host-mib 131072 --spec dspark --draft-experts 0 \
  --devices 0,1 --tensor-parallel --cuda-graph --host 127.0.0.1 --port 8080
```

b-tp-nograph is the b-tp line without `--cuda-graph`; the engine logs `CUDA Graphs off: host or disk experts decode eagerly under WDDM (--cuda-graph keeps the graphs)`. Benchmark as Setup 1, records under `tmp/workflows/deepseek-1214/runs/b/`.

### Measured

Measured 2026-12-15 (19:05-19:24Z); E01-H2; checkpoint `tmp/workflows/deepseek-1214/single.json`; CSVs `tmp/workflows/deepseek-1214/runs/b/b-tp-nograph-l1-128.csv`, `b-tp-nograph-l1-512.csv`, `b-tp-nograph-256.csv`; server logs `logs/dsv41-1214-b-dev.log`, `logs/dsv41-1214-b-tp.log`, `logs/dsv41-1214-b-tp-nograph.log`.

- b-dev, launched 19:05:51.8Z: refused in 547 ms with `ERROR startup failed | starting engine | 547 ms` and `ERROR DeepSeek-V4.1 runs on one device, or divides its routed experts over several with --tensor-parallel`; the process exited 2.06 s after launch; the engine also logged `peer access: none between CUDA devices 0-1; their transfers stage through host memory`
- b-tp, launched 19:06:06.6Z: the engine ignored the RTX PRO 5000 route profile stored by build 2026-12-03.2 and recalibrated it (3 min 0 s), read the weights in 67.7 s, then stopped before serving: `expert delivery: requested 802 (tag 1, width 24), prepared 801, completed 0, ... waiting for the call's copies for 120 s` on device 0 and `prepared 802, completed 0 ... waiting for a request for 120 s` on device 1, `driver model: WSL2 (WDDM)`; the engine's 120 s wait limit ended the process; 0 requests completed
- b-tp-nograph, launched 19:20:51Z, ready 60.8 s after launch:

| Reading | Value |
|---|---:|
| 512-token mean | 34.52 (rounds 34.84 / 34.66 / 34.07) |
| 512-token max | 34.84 |
| 128-token mean | 27.89 (16.17 / 31.63 / 35.88) |
| 256-token mean | 33.57 (32.48 / 34.19 / 34.05) |
| Decode-only at 512 | 34.72 |
| Drafts accepted | 68.9% (277/402) in each 512-token request |
| VRAM, index 1 / index 2 | 26,868 / 5,108 MiB after load; 37,550 / 5,108 after the level-1 runs |
| Placement | one expert cache of 4,138 MiB (503 slots) logged; pinned expert sources 125,955 MiB; misses copied by the GPU with no CPU share; graphs off |

- The two caches hold under 9,246 MiB of the 125,952 MiB (123.0 GiB) of routed experts
- The sweep was stopped 14 s after its start: 34.52 against Setup 1's 61.00 cannot change E01-H2 or the one-card layout of the many-user rung

### Traps

- `--devices 0,1` without `--tensor-parallel` is refused for DeepSeek-V4.1, as on NInfer 2026-12-03.2 (1017 recipe, Not measured or blocked)
- With `--cuda-graph`, two-card expert delivery stops with 0 requests completed, the same stall as 1017 trials T4 and T17; the run takes 14.5 minutes to exit, most of it a route recalibration of the RTX PRO 5000
- b-tp rewrote `/home/lab/.cache/ninfer/device-profiles.json` with a recalibrated RTX PRO 5000 route profile at 19:09:07Z

## Setup 3 - NInfer-all 2026-12-15.1, full IQ2_XXS build, many users, one card

Status: recorded - the many-user reading of the full build on the 8-lane fallback at 32,768 context (legacy lower-context diagnostic), 24.91 tok/s per request at 8 requests and 201.0 tok/s mean aggregate at 32 over 72 served; the 32-lane launch is refused, so E01-H3 is Blocked and the 8-lane readings are not scored; replaced as the many-user protocol winner by the cut build at the maximum 1,048,576 context (Setup 14, peak aggregate mean 269.61 at 32 lanes, half-rate point level 2); Setup 8's 28.93 / 278.9 at 32 lanes is a legacy lower-context diagnostic; below 1017 Setup 23 (28.80 / 291.9 over 189 served, NInfer 2026-12-03.2, 32,768 context).

### Serve

The 32-lane line (c32), refused:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $NI $M1214 --ngram-table $TBL1214 --model-id deepseek-v4.1-flash-1214 \
  --max-context 32768 --max-concurrency 32 --expert-residency host --expert-host-mib 131072 --cuda-graph --host 127.0.0.1 --port 8080
```

The 8-lane line (c8), measured:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $NI $M1214 --ngram-table $TBL1214 --model-id deepseek-v4.1-flash-1214 \
  --max-context 32768 --max-concurrency 8 --expert-residency host --expert-host-mib 131072 --cuda-graph --host 127.0.0.1 --port 8080
```

Benchmark, as 1017 Setup 23: probes; `$B --levels 1` with 128 tokens (timeout 1200 s) and 512 tokens (2400 s); the screen `$B --levels 4,8 --max-tokens 512 --timeout 2400`; the sweep `$B --levels 1,2,4,8,16,32 --max-tokens 512 --timeout 2400`.

### Measured

Measured 2026-12-15 (19:27-19:41Z); E01-H3; checkpoint `tmp/workflows/deepseek-1214/multi.json`; CSVs `tmp/workflows/deepseek-1214/runs/multi/c8-l1-128.csv`, `c8-l1-512.csv`, `c8-l48.csv`, `c8-sat512.csv`; server logs `logs/dsv41-1214-c32.log`, `logs/dsv41-1214-c8.log`.

- c32, launched 19:27:50Z: weights ready (129.0 GiB in 44.9 s), then `ERROR startup failed | initializing runtime | 583 ms` and `ERROR DeepSeek-V4.1: expert delivery needs 3747 MiB beside 896 MiB for the growing caches and 320 MiB kept free for CUDA graphs and kernel loading after workspace allocation`; exited 66.9 s after launch, 0 requests; the same refusal as 1017 Setup 19
- c8, launched 19:29:18Z, ready 48.7 s after launch: both probes passed; experts in pinned host memory 125,955 MiB; expert cache 3,800 MiB (462 slots) at start, described by the engine as elastic; KV 262,144 tokens; free 4.15 GiB; VRAM on index 1 19,174 MiB after load and 55,770 MiB after the screen
- Level 1: 128-token mean 41.64 (20.90 / 50.16 / 53.85; round 1 first-token wait 3.08 s); 512-token mean 45.11 (46.55 / 43.87 / 44.92), decode-only 45.41
- Screen at 512 tokens (the first concurrent load): 26.07 tok/s per request at 4 (2.49 s first-token wait) and 21.79 at 8 (2.01 s); aggregate mean 104.3 and 174.2, maximum 118.8 and 193.8

Sweep at 512 tokens:

| Level | Requests | Failed | Aggregate max | Aggregate mean | Per-request mean | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 67.4 | 66.6 | 66.57 | 0.07 |
| 2 | 6 | 0 | 104.3 | 101.4 | 50.71 | 0.067 |
| 4 | 12 | 0 | 156.1 | 152.2 | 38.06 | 0.088 |
| 8 | 24 | 0 | 199.9 | 199.1 | 24.91 | 0.19 |
| 16 | 48 | 0 | 203.6 | 200.3 | 18.72 | 10.417 |
| 32 | 96 | 24 | 204.7 | 201.0 | 15.25 | 20.646 |

- The 24 failures at level 32 are `HTTP 429 server overloaded`: the 8-lane server admits 8 running and 16 waiting requests
- The same 512-token single stream read 45.11 in the first level-1 run and 66.57 at the sweep's level 1, after the screen, while VRAM on the card rose from 19,174 to 55,770 MiB: the expert cache grows with use
- Against Setup 1's sweep (same engine, drafter on, 8 lanes): 24.91 against 20.59 per request at 8 (+21.0%) and 201.0 against 199.0 mean aggregate at 32 (+1.0%)
- Against 1017 Setup 23 (28.80 at 8, 291.9 at 32 over 189 served): -13.5% and -31.1%; against 1017 Setup 18's 8-lane sweep with the drafter (23.93, 202.6 over 72 served): +4.1% and -0.8%; the engine differs
- Host: no jev_block_scorer process at any check; load average 25.62 at launch and 61.77 at the end, most of it the server (ninfer-serve at 2,924 percent CPU at the end)

### Traps

- 32 lanes do not load on one card: the 32-lane state reservation leaves under 4,963 MiB (3,747 + 896 + 320) for expert delivery; the KV reservation scales with lanes times context (262,144 tokens = 8 x 32,768 at 8 lanes); 16 lanes and a shorter `--max-context` at 32 lanes are not measured
- The first readings of a fresh server are lower than later ones; compare servers at the same point in their run sequence

## Setup 4 - fixed 60-item quality set on the Setup 1 serve line

Status: recorded - 57/60 = 95.0 percent, on the E01-H4 confirmation line; the 3 misses write the correct value followed by a unit, so by value the replies are 60/60. E01-H4 Confirmed.

### Serve

The Setup 1 line unchanged (server id quality-serve, launched 19:46:00.9Z, ready 54.9 s after launch, log `logs/dsv41-1214-quality-serve.log`). Report 27's runner and items, unchanged, through a wrapper that also keeps every reply's content field (reasoning text is not kept):

```sh
QUALITY_KEY=local python3 -B tmp/workflows/deepseek-1214/quality_raw.py --base-url http://127.0.0.1:8080/v1 \
  --model deepseek-v4.1-flash-1214 --api-key-env QUALITY_KEY --items tmp/workflows/deepseek-v41-quality/items.jsonl \
  --out a5-quality-$(date -u +%Y%m%dT%H%M%SZ).csv
```

One request at a time, temperature 0, `max_tokens` 8192, stream false, the model's default reasoning; the last `ANSWER:` line, exact match with numeric normalisation (report 27).

### Measured

Measured 2026-12-15 (19:47:04-19:48:35Z); E01-H4; checkpoint `tmp/workflows/deepseek-1214/quality.json`; records `tmp/workflows/deepseek-1214/runs/quality/dsv41-1214-quality.csv`, `.csv.md`, `.csv.raw.jsonl`; client log `logs/dsv41-1214-quality.log`.

| Kind | Correct | Items |
|---|---:|---:|
| arithmetic | 22 | 24 |
| conversion | 11 | 12 |
| code | 12 | 12 |
| fact | 12 | 12 |
| all | 57 | 60 |

- Misses: q10 `ANSWER: 750 grams` (expected 750), q21 `ANSWER: 420 km/h` (expected 420), q30 `ANSWER: 45.72 cm` (expected 45.72)
- Latency mean 1.50 s, maximum 3.44 s; 5,815 completion tokens; drafts accepted 4,023/6,088 (66.1%); 0 errors
- The hosted reference and the 1017 Coder IQ2_XXS and converted ISTA 2.00 builds score 60/60 (report 27); the 1017 builds ran on NInfer 2026-12-03.2

### Traps

- The scorer compares the whole `ANSWER:` value, so a correct value written with a unit scores 0; read the raw replies before reading a drop as lost accuracy
- One item is 1.7 points; the set cannot resolve drops under about 5 points

## Setup 5 - NInfer-all 2026-12-15.1 + 1214 DSpark drafter, coding harness, one card

Status: winner for the coding harness among the 1214 setups (262,144 context; not a single-stream speed reading) - 8 of 8 runs of jupyterlab-hello-anim passed, the same pass rate as 1017 Setup 15; median Harbor wall 701.5 s against 1017's 386 s, with the engine, build, drafter depth and rebuilt task image differing. E01-H5 Confirmed.

### Serve

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $NI $M1214 --ngram-table $TBL1214 --model-id deepseek-flash \
  --max-context 262144 --max-concurrency 1 --expert-residency host --expert-host-mib 131072 --spec dspark --draft-experts 0 \
  --cuda-graph --kv-capacity 262144 --kv-dtype bf16 --default-reasoning-effort high --host 127.0.0.1 --port 8080
```

Kit, rebuilt 2026-12-15 by `tmp/workflows/deepseek-1214/kit.sh` (`logs/dsv41-1214-harness-kit.log`): harbor 0.3.0 with daytona 0.240.0 and litellm 1.82.6 in an environment made by hand, which is removed (for a new run, `make requirements` installs these versions in `.venv`); DeepSeek Harness `@deepseek-ai/dsh` 0.1.5-rc.1 offline tarballs in `tmp/agent-bench/dsh`, stock and goal-round patched by `src/scripts/dsh_headless_goal_patch.py`; task image `hb__gpu-benchmark-jupyterlab-hello-anim` (node v22.24.0, JupyterLab 4.7.0 from the unpinned `jupyterlab>=4.4,<5`); internal network `hb-e31-offline`; offline oracle reward 1 with 6/6 checks in 74 s. Relay and forwarder:

```sh
RELAY_TOKEN=$(cat tmp/workflows/e31-h145/relay.token) python3 -u src/scripts/openai_relay.py --listen $WORKSTATION_ADDRESS:8092 \
  --upstream http://127.0.0.1:8080 --token-env RELAY_TOKEN --log logs/dsv41-1214-relay-local.jsonl
```

The forwarder container `hb-e31-forwarder` on `hb-e31-offline` passes ports 8091 and 8092 to the workstation address (`tmp/workflows/deepseek-1214/harness.sh`). `make create_environment` and `make requirements` install Harbor for the run command and JupyterLab for the screenshot in `.venv`. One run (the campaign ran `tmp/workflows/deepseek-1214/run_harness_trial.sh <i>`, which writes under its record folder):

```sh
RELAY_TOKEN=$(cat tmp/workflows/e31-h145/relay.token) HARBOR_DOCKER_NETWORK=hb-e31-offline \
.venv/bin/python src/scripts/qbench_agent.py --agent dsh --url http://127.0.0.1:8080 \
  --agent-url http://$FWD:8092 --model deepseek-flash --task src/scripts/codegen_task/harbor/jupyterlab-hello-anim \
  --agent-timeout 3600 --max-output 65536 --context 262144 --label dsv41-1214-hello-anim-r<i> \
  --out agent-dsv41-1214-hello-anim-r<i>.json
```

### Measured

Measured 2026-12-15 (19:54:35-21:50:32Z); E01-H5; checkpoint `tmp/workflows/deepseek-1214/quality.json`; reading `tmp/workflows/deepseek-1214/runs/harness/harness-reading.json`; results `reports/results/dsv41-1214/agent-dsv41-1214-hello-anim-r<id>.json`; driver log `logs/dsv41-1214-harness.log`; server log `logs/dsv41-1214-harness-serve.log`.

- Load: every flag accepted, `--kv-dtype bf16` included (`capacity | KV 262,144 tokens, bf16, explicit`); ready 48.8 s after launch; expert cache 3,896 MiB (474 slots); pinned expert sources 125,955 MiB; free 4.25 GiB; VRAM on index 1 27,364 MiB after load; probes and the tool-call chain check through the relay passed

| Run | Harbor wall s | Reward | Checks | Galata screenshot |
|---|---:|---:|---|---|
| r1 | 1,247.7 | 1 | 6/6 | passed |
| r2 | 609.7 | infrastructure failure (IncompleteRead) | - | - |
| r3 | 10.7 | infrastructure failure (RuntimeError, Docker daemon unavailable) | - | - |
| r2-retry1 | 716.6 | 1 | 6/6 | passed |
| r3-retry1 | 643.5 | 1 | 6/6 | passed |
| r4 | 686.4 | 1 | 6/6 | passed |
| r5 | 827.8 | 1 | 6/6 | passed |
| r6 | 931.5 | 1 | 6/6 | passed |
| r7 | 553.5 | 1 | 6/6 | passed |
| r8 | 427.2 | 1 | 6/6 | failed |

- 8 of 8 scored runs passed; Harbor wall median 701.5 s, mean 754.3 s, range 427.2-1,247.7 s (cap 3,600 s)
- 348 requests in the scored runs, all HTTP 200; largest prompt 164,040 tokens; 289,391 generated tokens; drafts accepted 185,443/326,049 (56.9%) at 5 drafts
- Against 1017 Setup 15 (E31-H145, IQ1_M 1.75 build, 3 drafts, NInfer 2026-12-03.2): the same 8 of 8; Harbor wall median 701.5 s against 386 s (+81.7%); drafts 56.9% against 68.8% (122,072/177,546); 289,391 generated tokens against 193,666 (`tmp/workflows/e31-h145/run-local.md`)
- r8's screenshot failed with the console error `Widgets added to app shell must have unique id property.`, the same error as 1017's r4; the screenshot is not part of the reward
- Host: no jev_block_scorer process before any run; load average 17.52 to 47.77 at run starts

### Traps

- The Docker socket was unavailable at 20:26:36-20:26:55Z: r2's exec stream was cut while its agent kept running against the one-lane server, and r3 failed at image build; `harness.sh` now waits for Docker and removes leftover task containers before each run; an infrastructure failure is retried once and counted apart from reward 0 (E31-H145 rule)
- The task image installs JupyterLab from an unpinned range; a rebuild can change the JupyterLab version under the task

## Setup 6 - NInfer-all 2026-12-15.1 + 1214 DSpark drafter, one card, cut build

Status: legacy lower-context diagnostic (32,768 context, measured 2026-12-15 before the maximum-context rule), not a current protocol result - at 32,768 it reads 117.40 tok/s mean at 512 tokens, 117 percent of the 100 tok/s target, with 57/60 on the fixed 60-item set; 2.9 percent above 1017 Setup 20 (114.05 at 32,768 context), so it cleared the 114.05 line at which E02-H6 replaces the 1017 single-user winner; Setup 20 ran on NInfer 2026-12-03.2, so the difference cannot be attributed to the model alone. The build is expert-pruned like the 1017 Coder build. E02-H6 Confirmed at 32,768 context. The strongest single-stream reading at the maximum 1,048,576 context is Setup 13 (110.33 at 512; 57/60, prompt answered), which reads 6.0 percent below this 117.40 as a cross-context comparison; Setup 13 was measured at level 1 only, with no 512-token saturation ladder on its serve line, so its protocol measurement is incomplete and it is not named a winner.

### Serve

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $NI $M1214C --ngram-table $TBL1214 --model-id deepseek-v4.1-flash-1214-onecard \
  --max-context 32768 --max-concurrency 8 --expert-residency device --spec dspark --draft-experts 0 --host 127.0.0.1 --port 8080
```

The flags are 1017 Setup 20's with `--draft-experts 0`, which keeps all 128 experts of the 1214 drafter on the card (Setup 1, Traps). The engine logs `DSpark speculative decoding, up to 5 drafts a round while their confidence is at least 0.50, one decoding request at a time, every expert on the GPU`; CUDA graphs are on without a flag for device experts (`CUDA graphs ready | 1.5s`).

Benchmark, as Setup 1 with the cut's model id, then the fixed 60-item set on the same server:

```sh
python3 -B tmp/workflows/deepseek-v41-others/ninfer-probe.py deepseek-v4.1-flash-1214-onecard
BC="python3 -B src/scripts/bench_saturation.py --base-url http://127.0.0.1:8080 --model deepseek-v4.1-flash-1214-onecard --repeats 3"
$BC --levels 1 --max-tokens 128 --timeout 1200 --csv-out O5-l1-128.csv --md-out O5-l1-128.md
$BC --levels 1 --max-tokens 512 --timeout 2400 --csv-out O5-l1-512.csv --md-out O5-l1-512.md
$BC --levels 1 --max-tokens 256 --timeout 1200 --csv-out O5-256.csv --md-out O5-256.md
QUALITY_KEY=local python3 -B tmp/workflows/deepseek-1214/quality_raw.py --base-url http://127.0.0.1:8080/v1 \
  --model deepseek-v4.1-flash-1214-onecard --api-key-env QUALITY_KEY --items tmp/workflows/deepseek-v41-quality/items.jsonl \
  --out O5-quality-$(date -u +%Y%m%dT%H%M%SZ).csv
```

### Measured

Measured 2026-12-15 at 32,768 context - legacy lower-context diagnostic (arm O5, 21:56:09-21:58:42Z, after a GPU wait from 20:30:56Z while the coding harness of Setup 5 held index 1); E02-H6; checkpoint `tmp/workflows/deepseek-1214-faster/arms.json`; CSVs `tmp/workflows/deepseek-1214-faster/runs/O5/O5-l1-128.csv`, `O5-l1-512.csv`, `O5-256.csv`; quality `runs/quality/dsv41-1214f-O5-quality.csv` with `.md` and `.raw.jsonl`; server log `logs/dsv41-1214f-O5.log`.

| Reading | Value |
|---|---:|
| 512-token mean | 117.40 (rounds 113.08 / 120.00 / 119.12) |
| 512-token max | 120.00 |
| 128-token mean | 100.58 (59.41 / 121.46 / 120.86; round 1 first-token wait 0.937 s, the first request of the server life) |
| 256-token mean | 112.01 (112.36 / 111.85 / 111.83) |
| Decode-only | 118.27 at 512; 118.07 at 128 |
| First-token wait at 512, mean | 0.032 s |
| Drafts accepted | 64.5% (879/1,362) at 512; 63.7% (218/342) at 128; 60.4% (411/681) at 256 |
| VRAM, index 1 | 79,268 MiB after load and after the runs; 64 MiB after the stop |
| Placement | every routed expert on the card; KV 262,144 tokens, bf16; runtime 1.71 GiB; free 17.1 GiB after startup |
| Load | ready 16.2 s after launch; 74.8 GiB of weights in 8.4 s at 8.95 GiB/s from the page cache |

Fixed 60-item set on the same server (21:56:57-21:58:38Z), report 27's runner, items and scorer unchanged:

| Kind | Correct | Items |
|---|---:|---:|
| arithmetic | 22 | 24 |
| conversion | 12 | 12 |
| code | 12 | 12 |
| fact | 11 | 12 |
| all | 57 | 60 |

- Misses: q10 `750 grams` (expected 750) and q21 `420 km/h` (expected 420), which the full build also writes with a unit; q59 (fact, expected Carbon) returned no answer after 8,192 completion tokens (42.83 s), and the full build answered it; the cut answers q30, which the full build wrote with a unit; by value 59/60
- Latency mean 1.69 s with q59 and 0.99 s without it; drafts accepted 64.9% (4,106/6,322) over the 60 requests; 57/60 is 0 points under the full build's 57/60 (Setup 4), so the 5-point rule of E02-H6 does not apply
- Against Setup 1 (61.00, same engine and day): +92.5 percent; against 1017 Setup 20 (114.05 at 512, 109.67 at 128, 111.84 at 256; NInfer 2026-12-03.2): +2.9, -8.3 and +0.2 percent; the 128-token mean carries the first request of the server life
- Host: no jev_block_scorer process; load average 10.36 at the gate pass and 11.00 after the 512-token run

### Traps

- ISTA-DASLab chose the expert list on 1017 with coding calibration, not on 1214; the 60-item set cannot resolve drops under about 5 points, and the only other quality measurement of the cut is the coding harness of Setup 11 (E03-H12)
- The 1214 drafter is larger than the 1017 STQ drafter: 79,268 MiB on the card against Setup 20's 75,338 MiB
- The file header provenance still names the 1214 conversion sources; the cut is recorded in `cut-result.json` and in the NAS sidecar
- The first 128-token request of a server life reads low (59.41); read the 512-token mean as the score

## Setup 7 - NInfer-all 2026-12-15.1 + 1214 DSpark drafter at confidence 0.35, one card, cut build

Status: not recommended - 107.22 tok/s mean at 512 tokens at 32,768 context (legacy lower-context diagnostic), 8.7 percent below Setup 6 (117.40 at 32,768; both legacy); at 512 tokens the drafter proposed 39.6 percent more drafts and 4.8 percent more were accepted, so each round verified more rejected positions. E02-H7 Refuted.

### Serve

The Setup 6 line with `--draft-confidence 0.35`; the engine logs `up to 5 drafts a round while their confidence is at least 0.35`. The lever comes from a published one-card RTX PRO 6000 run of a 1214 NInfer build (yusufefeerg, native Linux, host experts): 154.85 and 154.98 tok/s at 0.35 against 147.57 at the default 0.5. Benchmark as Setup 6 without the quality set.

### Measured

Measured 2026-12-15 (arm O5c, 21:59:00-21:59:53Z); E02-H7; CSVs `tmp/workflows/deepseek-1214-faster/runs/O5c/`; server log `logs/dsv41-1214f-O5c.log`.

| Reading | Value |
|---|---:|
| 512-token mean | 107.22 (rounds 107.53 / 107.33 / 106.81) |
| 128-token mean | 99.31 (79.39 / 109.34 / 109.21) |
| 256-token mean | 100.47 (100.47 / 100.54 / 100.40) |
| Decode-only at 512 | 108.00 |
| Drafts accepted | 48.4% (921/1,902) at 512; 49.2% (224/455) at 128; 44.4% (432/972) at 256 |
| VRAM, index 1 | 79,268 MiB after load and after the runs |

### Traps

- The published gain at 0.35 (+4.9 percent) was measured with host experts under native Linux; with every expert on this card the longer draft rounds lose 8.7 percent

## Setup 8 - NInfer-all 2026-12-15.1, one-card cut build, many users

Status: legacy lower-context diagnostic (32,768 context, measured 2026-12-15 before the maximum-context rule), not the current many-user protocol result - at 32,768 it reads 28.93 tok/s per request at 8 requests and 278.9 tok/s mean aggregate at 32 (290.9 maximum), 189 of 189 sweep requests served; 16.1 and 38.8 percent above the full build's 8-lane Setup 3; against 1017 Setup 23 (28.80 / 291.9, NInfer 2026-12-03.2, 32,768 context) +0.5 percent at 8 and -4.5 percent at 32, so 1017 Setup 23 remains higher at 32 requests. E02-H8 Confirmed at 32,768 context. The many-user protocol winner at the maximum 1,048,576 context is Setup 14 (peak aggregate mean 269.61 at 32 lanes, half-rate point level 2, 0/189 failed); comparing this 278.9 with it is cross-context.

### Serve

The Setup 6 line with `--max-concurrency 32` and without `--spec dspark`, as 1017 Setup 23:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $NI $M1214C --ngram-table $TBL1214 --model-id deepseek-v4.1-flash-1214-onecard \
  --max-context 32768 --max-concurrency 32 --expert-residency device --host 127.0.0.1 --port 8080
```

Benchmark, as Setup 3 with `$BC` of Setup 6: probes; `$BC --levels 1` with 128 tokens (timeout 1200 s) and 512 tokens (2400 s); the screen `$BC --levels 4,8 --max-tokens 512 --timeout 2400`; the sweep `$BC --levels 1,2,4,8,16,32 --max-tokens 512 --timeout 2400`.

### Measured

Measured 2026-12-15 at 32,768 context - legacy lower-context diagnostic (arm O32, 22:00:09-22:09:24Z); E02-H8; CSVs `tmp/workflows/deepseek-1214-faster/runs/O32/O32-l1-128.csv`, `O32-l1-512.csv`, `O32-l48.csv`, `O32-sat512.csv`; server log `logs/dsv41-1214f-O32.log`.

- Load: ready 14.2 s after launch; 67.4 GiB of weights in 8.0 s from the page cache (the drafter is not loaded without `--spec`); 32 sequences; KV 1,048,576 tokens, bf16; runtime 2.66 GiB; free 23.5 GiB; VRAM on index 1 72,678 MiB after load and after the screen; both probes passed
- Level 1: 512-token mean 86.81 (86.99 / 86.96 / 86.47), decode-only 87.26; 128-token mean 80.45 (68.23 / 86.51 / 86.62)
- Screen at 512 tokens: 44.9 tok/s per request at 4 and 28.22 at 8; aggregate mean 179.5 and 225.6

Sweep at 512 tokens:

| Level | Requests | Failed | Aggregate max | Aggregate mean | Per-request mean | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 85.7 | 85.6 | 85.64 | 0.031 |
| 2 | 6 | 0 | 131.5 | 130.7 | 65.38 | 0.04 |
| 4 | 12 | 0 | 183.9 | 183.8 | 45.95 | 0.063 |
| 8 | 24 | 0 | 231.4 | 231.4 | 28.93 | 0.123 |
| 16 | 48 | 0 | 222.7 | 218.0 | 13.63 | 0.648 |
| 32 | 96 | 0 | 290.9 | 278.9 | 8.73 | 1.015 |

- Against 1017 Setup 23 (45.3 / 28.80 per request at 4 / 8, 299.4 / 291.9 maximum / mean aggregate at 32, single stream 83.77; NInfer 2026-12-03.2): +1.4 and +0.5 percent per request, -2.8 and -4.5 percent aggregate at 32, +3.6 percent single stream
- Against Setup 3 (24.91 at 8, 201.0 at 32, same engine): +16.1 and +38.8 percent; the cut serves 32 lanes with 0 HTTP 429, where the full build admits 8 running and 16 waiting requests
- Host: no jev_block_scorer process; load average 12.44 at the gate pass and 9.39 before the sweep; the main workflow verifier's `sha256sum -c` over the two 1214 files (22:05:08-22:10:16Z, `logs/dsv41-1214-verify-sha256.log`; 99.9 percent CPU in the end-O32 process list) ran beside about the last two level-16 rounds and all three level-32 rounds, so the -4.5 percent against 1017 Setup 23 at 32 requests was measured beside it

### Traps

- Per-request speed falls from 28.93 at 8 requests to 13.63 at 16, and the mean aggregate at 16 (218.0) is below the one at 8 (231.4)
- Without `--spec` one request decodes 86.81 tok/s at 32,768 context, not Setup 6's 117.40 (both legacy lower-context readings); a single user is served by Setup 13 at the maximum 1,048,576 context (110.33)

## Setup 9 - NInfer-all 2026-12-15.1 + 1214 DSpark drafter at 3 drafts, full IQ2_XXS build, one card

Status: recorded - the fastest setup of the full 384-expert build on one card at 32,768 context (legacy lower-context diagnostic): 74.77 tok/s mean at 512 tokens on a fresh server (E02-H9 Confirmed, +22.6 percent over Setup 1's 5 drafts) and 98.60 after a warm-up of 4 and 8 concurrent requests (E02-H10 Confirmed, +31.9 percent over the fresh reading); the warm reading is 16.0 percent below the cut build at 32,768 context (Setup 6, 117.40, legacy lower-context diagnostic).

### Serve

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $NI $M1214 --ngram-table $TBL1214 --model-id deepseek-v4.1-flash-1214 \
  --max-context 32768 --max-concurrency 8 --expert-residency host --expert-host-mib 131072 --spec dspark --draft-experts 0 \
  --cuda-graph --draft-tokens 3 --host 127.0.0.1 --port 8080
```

The Setup 1 line with `--draft-tokens 3`, 1017 Setup 18's depth; the engine logs `DSpark speculative decoding, up to 3 drafts a round while their confidence is at least 0.50`. Benchmark in one server life: the Setup 1 level-1 runs (fresh), then the warm-up `$B --levels 4,8 --max-tokens 512 --timeout 2400`, then the level-1 runs again (warm).

### Measured

Measured 2026-12-15 (arm F1: launch 22:09:49Z, warm-up 22:11:37-22:13:37Z, warm runs 22:13:38-22:14:07Z, stop 22:14:39Z); E02-H9 (fresh) and E02-H10 (warm, arm F1w); CSVs `tmp/workflows/deepseek-1214-faster/runs/F1/F1-l1-128.csv`, `F1-l1-512.csv`, `F1-256.csv` (fresh), `F1-w-l48.csv` (warm-up), `F1-w-l1-128.csv`, `F1-w-l1-512.csv`, `F1-w-256.csv` (warm); server log `logs/dsv41-1214f-F1.log`.

| Reading | Fresh server (F1) | After the warm-up (F1w) |
|---|---:|---:|
| 512-token mean | 74.77 (rounds 72.03 / 76.40 / 75.89) | 98.60 (rounds 101.63 / 96.69 / 97.47) |
| 512-token max | 76.40 | 101.63 |
| 128-token mean | 58.08 (23.54 / 73.73 / 76.98; round 1 first-token wait 3.319 s) | 95.77 (95.49 / 95.01 / 96.82) |
| 256-token mean | 76.98 (73.73 / 78.63 / 78.57) | 97.70 (97.85 / 96.67 / 98.59) |
| Decode-only at 512 | 75.48 | 99.67 |
| First-token wait at 512, mean | 0.064 s | 0.056 s |
| Drafts accepted at 512 | 72.2% (882/1,221) | 69.6% (870/1,250) |
| VRAM, index 1 | 27,232 MiB after load; 38,578 after the fresh runs | 65,064 MiB after the warm-up and after the warm runs |

- Warm-up at 512 tokens: 36 of 36 served; 30.96 tok/s per request at 4 and 23.56 at 8; first-token wait 2.653 s and 2.745 s mean
- Load: ready 57.2 s after launch; 136.4 GiB of weights in 43.2 s at 3.15 GiB/s; expert cache 3,984 MiB (485 slots) at start; pinned expert sources 125,955 MiB; missing experts split between copies and 32 pinned CPU threads; free 4.28 GiB after startup; server VmRSS 138,524,832 kB
- Against Setup 1 (61.00 at 5 drafts, same engine): +22.6 percent fresh and +61.6 percent warm; against 1017 Setup 18 (76.73 at 3 drafts, NInfer 2026-12-03.2): -2.6 percent fresh and +28.5 percent warm
- Host: no jev_block_scorer process; load average 12.24 at the gate pass, 27.16 after the fresh 256-token run and 43.16 before the warm runs, most of it the server (789 and 2,243 percent CPU); the main workflow verifier's `sha256sum -c` over the two 1214 files ran beside the load until 22:10:16Z (99.9 percent CPU in the start-F1 process list) and ended before the first timed run (22:10:55Z); an outside graph-engine python process (`A4_base.py`) is in the process lists from the warm 256-token run (140 percent CPU) to the end (117 percent)

### Traps

- The expert cache grows with use (VRAM 38,578 to 65,064 MiB during the warm-up), so a long-running server reads about 32 percent faster than a fresh one; compare readings at the same point of the server life and state the warm-up
- Setup 1's 5-draft line was measured only on a fresh server, so the gain of 3 drafts over 5 is measured for a fresh server only

## Setup 10 - NInfer-all 2026-12-15.1 + 1214 DSpark drafter at 3 drafts, GPU copies only, full IQ2_XXS build, one card

Status: not recommended - at 32,768 context (legacy lower-context diagnostic, measured before the maximum-context rule; not a current protocol result and not comparable like for like with the 1,048,576-context readings), with `--expert-dma-share 1` the warm 512-token mean is 100.05 tok/s, 1.5 percent above Setup 9 warm (98.60) and inside the null band, and the fresh mean is 66.22, 11.4 percent below Setup 9 fresh (74.77). E02-H11 Refuted (null).

### Serve

The Setup 9 line with `--expert-dma-share 1`; the engine logs `missing experts copied to the GPU` where Setup 9 logs a split between copies and 32 pinned threads. The lever comes from the same published run as Setup 7 (yusufefeerg): 151.19 tok/s with every miss copied by the GPU against 147.57 with the automatic split. Benchmark as Setup 9.

### Measured

Measured 2026-12-15 (arm F1d: launch 22:15:03Z, warm-up 22:16:55-22:19:01Z, stop 22:20:02Z); E02-H11; CSVs `tmp/workflows/deepseek-1214-faster/runs/F1d/` (the phases of Setup 9); server log `logs/dsv41-1214f-F1d.log`.

| Reading | Fresh server | After the warm-up |
|---|---:|---:|
| 512-token mean | 66.22 (rounds 66.12 / 66.03 / 66.52) | 100.05 (rounds 101.92 / 102.60 / 95.64) |
| 128-token mean | 56.05 (22.40 / 70.96 / 74.80; round 1 first-token wait 3.340 s) | 95.14 (93.68 / 94.91 / 96.84) |
| 256-token mean | 68.54 (65.35 / 69.93 / 70.34) | 97.67 (93.38 / 100.84 / 98.80) |
| Decode-only at 512 | 66.79 | 100.98 |
| Drafts accepted at 512 | 72.2% (882/1,221) | 68.7% (873/1,270) |
| VRAM, index 1 | 27,236 MiB after load; 38,606 after the fresh runs | 65,154 MiB after the warm-up |

- Warm-up at 512 tokens: 36 of 36 served; 28.64 tok/s per request at 4 and 22.83 at 8
- Host: no jev_block_scorer process; load average 25.42 at the gate pass, 20.73 before the fresh 512-token run and 10.98 before the warm 512-token run; an outside graph-engine python process (`A4_base.py`) is in every F1d process list at 102 to 112 percent CPU, beside every phase; at the start of Setup 9's warm 512-token run, the control of the warm comparison, it is not in the process list

### Traps

- The warm gain (+1.5 percent) is inside the spread of the warm rounds (95.64 to 102.60); the fresh loss (-11.4 percent) is outside the spread of both fresh arms (66.03 to 66.52 against 72.03 to 76.40)

## Setup 11 - NInfer-all 2026-12-15.1 + 1214 DSpark drafter, coding harness, one card, cut build

Status: recorded - 8 of 8 runs of jupyterlab-hello-anim passed on the cut build of Setup 6 at 262,144 context (not a single-stream speed reading), the same pass rate as the full build (Setup 5), so the cut keeps the pass rate on this task; median Harbor wall 881.5 s, 25.7 percent above Setup 5's 701.5 s, so Setup 5 stays the coding-harness winner. E03-H12 Confirmed.

### Serve

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $NI $M1214C --ngram-table $TBL1214 --model-id deepseek-flash \
  --max-context 262144 --max-concurrency 1 --expert-residency device --spec dspark --draft-experts 0 \
  --cuda-graph --kv-capacity 262144 --kv-dtype bf16 --default-reasoning-effort high --host 127.0.0.1 --port 8080
```

The Setup 5 line with the cut build (`$M1214C`, Setup 6) and `--expert-residency device` in place of `--expert-residency host --expert-host-mib 131072`; every flag accepted. Kit, relay and forwarder as Setup 5, driven by `tmp/workflows/deepseek-1214-close/harness.sh` (log `logs/dsv41-1214c-harness.log`). One run (the campaign ran `tmp/workflows/deepseek-1214-close/run_harness_trial.sh <i>`, which writes under its record folder):

```sh
RELAY_TOKEN=$(cat tmp/workflows/e31-h145/relay.token) HARBOR_DOCKER_NETWORK=hb-e31-offline \
.venv/bin/python src/scripts/qbench_agent.py --agent dsh --url http://127.0.0.1:8080 \
  --agent-url http://$FWD:8092 --model deepseek-flash --task src/scripts/codegen_task/harbor/jupyterlab-hello-anim \
  --agent-timeout 3600 --max-output 65536 --context 262144 --label dsv41-1214c-hello-anim-r<i> \
  --out agent-dsv41-1214c-hello-anim-r<i>.json
```

### Measured

Measured 2026-12-15 to 2026-12-16 (22:56:12Z to 00:55:18Z); E03-H12; reading `tmp/workflows/deepseek-1214-close/runs/harness/harness-reading.json`; per-run checkpoint `tmp/workflows/deepseek-1214-close/harness.json`; results `tmp/workflows/deepseek-1214-close/runs/harness/r<i>/`; server log `logs/dsv41-1214c-harness-serve.log`.

- Load: ready 14.2 s after launch (engine total 12.3 s, weights 74.8 GiB); `capacity | KV 262,144 tokens, bf16, explicit | pages 0/0 | runtime 1.55 GiB | free 17.4 GiB`; `CUDA graphs ready | 792 ms`; VRAM on index 1 78,964 MiB after load and 64 MiB after the stop; probes and the tool-call chain check through the relay passed

| Run | Harbor wall s | Reward | Checks | Largest prompt | Drafts accepted | Galata screenshot |
|---|---:|---:|---|---:|---:|---|
| r1 | 773.1 | 1 | 6/6 | 180,705 | 55.5% | passed |
| r2 | 993.5 | 1 | 6/6 | 208,851 | 55.7% | passed |
| r3 | 1,054.5 | 1 | 6/6 | 196,321 | 53.7% | passed |
| r4 | 676.7 | 1 | 6/6 | 170,196 | 57.5% | passed |
| r5 | 855.0 | 1 | 6/6 | 194,560 | 54.1% | passed |
| r6 | 782.5 | 1 | 6/6 | 182,157 | 54.0% | passed |
| r7 | 908.0 | 1 | 6/6 | 172,606 | 55.8% | passed |
| r8 | 981.6 | 1 | 6/6 | 208,870 | 54.8% | failed |

- 8 of 8 runs passed, 0 infrastructure failures; Harbor wall median 881.5 s, mean 878.1 s, range 676.7-1,054.5 s (cap 3,600 s)
- 610 requests, all HTTP 200; largest prompt 208,870 tokens; 496,983 generated tokens; drafts accepted 316,054/574,440 (55.0%) at 5 drafts
- Against Setup 5 (full build, host experts, same engine and kit): the same 8 of 8; Harbor wall median 881.5 s against 701.5 s (+25.7%); 496,983 generated tokens against 289,391 (+71.7%) over 610 requests against 348; token-weighted decode 110.9 tok/s against 74.1 (+49.7%, `tmp/workflows/deepseek-1214-close/runs/harness/decode-rate.txt`)
- Against 1017 Setup 15 (386 s median, NInfer 2026-12-03.2): +128.4%
- r8's screenshot failed with the console error `Widgets added to app shell must have unique id property.`, the same error as Setup 5's r8; the screenshot is not part of the reward
- Host: no jev_block_scorer process before any run; load average 3.16 to 8.63 at run starts

### Traps

- Faster decode does not shorten the agent task here: the agent on the cut build made more requests and generated 71.7 percent more tokens, so each run took longer than on the full build; 7 of the 8 cut runs generated more tokens than every one of the 8 scored full-build runs (cut r4, at 45,685, is below two of them), so on this task the difference is larger than the spread between runs; it is attributed to the E03-H12 lever (the cut build and device residency, changed together); only one task was measured

## Setup 12 - Project Maya v1.2.19, DeepSeek-V4.1-Flash-1214 Maya-XS, RTX PRO 6000 + RTX PRO 5000 pair, 1,048,576 context

Status: recorded as a measured arm at the maximum 1,048,576-token context; second single stream behind Setup 13 - 70.67 tok/s mean wall at 512 tokens on the default config (parallel 1, DSpark on), the same 1,048,576 context at which Setup 13 reads 110.33 (Setup 13 is 1.56x Maya-XS at 512; like-for-like comparison). Against Setup 6's legacy 117.40 at 32,768 context Maya-XS is 46.73 tok/s (39.8 percent) below, a cross-context comparison only; Setup 6 ran at 32,768 context on 2026-12-15, before the maximum-context rule, and Setup 12 ran at the maximum 1,048,576-token context on 2026-12-16. Maya-XS has the faster near-1M prefill (2,624.8 tok/s against Setup 13's 1,153.21 tok/s) and the higher quality score (59/60 against 57/60); NInfer has the faster near-1M decode (109.41 against 69.7 tok/s). It answers a 1,034,996-token prompt with 7391. Two 512-token saturation ladders ran on this setup at 1,048,576: the default config (parallel 1) peaks at 74.13 tok/s mean aggregate at level 16 with half-rate point level 4 and 0/189 failed (E05-H24 Refuted (null) on the 1.5x peak bar; the server queues requests serially), and the `--parallel 8` variant peaks at 144.78 tok/s at level 16 with half-rate point level 4 and 0/189 failed. E04-H13, E04-H15, E04-H16, E04-H17 and E04-H18 Confirmed; E04-H14 Refuted; E05-H24 Refuted (null).

### Serve

Project Maya v1.2.19 at source commit `f8cbd3e0ba75bd661664dc146ea64ec5ea1017fb` (tag `v1.2.19`, VERSION file `1.2.19`), checkout `logs/deepseek-maya-1216/src/project-maya`, binary `build/maya-ds4` (62,041,448 bytes, sha256 `980b59fb39400c090648eff199ce1fa268b97355d59ae5c6086765d43818bec6`), built for sm_120 under WSL2 with CUDA 13.5 and the header-wheel workaround `.cuda-headers` (`nvidia-cuda-profiler-api==13.5.76`, `nvidia-nvtx==13.5.76`). Project Maya lists WSL2 as unsupported; the build and serve ran under WSL2 with no WSL line in the engine log or server console. Setup command, run from the checkout:

```sh
cd /home/lab/workspace/learning/projects/gpu-benchmark/logs/deepseek-maya-1216/src/project-maya && CPATH=/home/lab/workspace/learning/projects/gpu-benchmark/logs/deepseek-maya-1216/src/project-maya/.cuda-headers/nvidia/cu13/include ./maya.sh --setup --backend cuda --model deepseek-1214-maya-xs --context 1048576 --gpus 1,2 --no-start --plain --yes --no-vision --models-dir /home/lab/workspace/learning/projects/gpu-benchmark/models > /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/deepseek-maya-1216/logs/setup.log 2>&1 &
```

- config `logs/deepseek-maya-1216/src/project-maya/maya-deepseek-1214-maya-xs.json` (sha256 `09bb0d77f71cc0ebb2ac24a7af92218f9ac0c854d8e589964683eefba12c3d77`): `"gpu": [1, 2]` (RTX PRO 6000 Blackwell Max-Q on nvidia-smi index 1, RTX PRO 5000 72GB Blackwell on index 2; GPU 0 not used), port 8080, model_name `deepseek-v4.1-flash-1214`, args `--pack .../models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4 --max-context 1048576 --tp 1 --vision off --ablate .../models/refusal-directions/DeepSeek-V4.1-Flash-1214-refusal-direction.gguf --ablate-default off --dspark on`; the refusal direction is loaded with `--ablate-default off` (off until switched on)
- sampling defaults (Maya-XS Balanced preset; config and `/health`): temperature 0.6, top_p 0.95, top_k 20, min_p 0.0, reasoning_effort high, thinking budget 32768 tokens; probes, readings and quality sent temperature 0
- model: `peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF` revision `af3e71e8120a88709a64417421ca52f06da39882`, 5 Maya-XS shards plus the DSpark drafter (`dspark/dspark-xs2.bin`, `dspark/dspark-xs2.json`) and vision tower (`vision/vision.bin`, `vision/vision.json`), 9 files 283,345,878,680 B (283.35 GB decimal, 264 GiB; the 5 Maya-XS shards 278.1 GB), sha256 0 mismatches against `logs/deepseek-maya-1216/src/project-maya/tools/ds4/download_1214.json` (`tmp/workflows/deepseek-maya-1216/logs/model-sha256.log`, `SUMMARY files=9 mismatches=0`); setup step 5 accepts existing files by manifest size only, so the 9 files were re-hashed directly by `verify_model_sha.py`
- setup speed calibration: DSpark kept, 83.63 tok/s with the drafter against 36.65 without (+128 percent; setup log prints 83.6 against 36.6, chat 60.5 against 24.4, code 93.2 against 47.9, tool calls 116.0 against 50.1)
- start command (state.json `start_command`; the detached launch from `load.md` wraps it with `setsid nohup ... > tmp/workflows/deepseek-maya-1216/logs/server-console.log 2>&1 < /dev/null &`):

```sh
cd /home/lab/workspace/learning/projects/gpu-benchmark/logs/deepseek-maya-1216/src/project-maya && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 .venv/bin/python maya.py --config /home/lab/workspace/learning/projects/gpu-benchmark/logs/deepseek-maya-1216/src/project-maya/maya-deepseek-1214-maya-xs.json --port 8080
```

- saturation variant: the 512-token ladder ran on `logs/deepseek-maya-1216/src/project-maya/maya-deepseek-1214-maya-xs.sat.json` (sha256 `b102aea077a9523c0d6fcb34f8a698144bf5323bfdf337c84bf1f0f0a677b3b5`), which differs from the default config only by `--parallel 8` and the log path; the start command is the same with `.sat.json`. It logs `ds4: --parallel 8: 8 conversations at once, each its own rings and KV (7.85 GB more VRAM for the other 7, from the experts' room)` and `maya ds4 serve: 8 conversations at once (--parallel)`; 556 of GPU index 2's 9,600 routed experts (4.0 GB) moved to the CPU lane in RAM (metrics `expert_slots` 14804, `cpu_experts` 556, `ram_experts` 556), KV caches on CUDA0 and CUDA1 (per-GPU `ctx` 1048576, `kv_ram` 0), ready in 55 s (2026-12-16T20:23:29Z after launch 20:22:34Z), both probes passed. The default config has no `--parallel` (parallel 1) and 0 routed experts on the CPU lane.

### Measured

Measured 2026-12-16; checkpoints `tmp/workflows/deepseek-maya-1216/` (`register-max.md`, `acquire.md`, `load.md`, `measure.md`, `measure.json`, `prompt.md`, `context-1m.md`, `saturation.md`, `saturation.json`, `record.md`, `verify.md`, `teardown.md`, `state.json`); ledger E04-H13 to E04-H18 and E05-H24; `hypothesis-tools check` exits 0 (`OK: 25 hypotheses, no errors, 0 warnings`, `tmp/workflows/deepseek-1214-highctx/record.md`). Engine logs `logs/deepseek-maya-1216/src/project-maya/maya-deepseek-1214-maya-xs.log` and `.sat.log`.

Load at 1,048,576 (default config, parallel 1, DSpark on):

- launched 2026-12-16T20:07:36Z; ready 2026-12-16T20:08:16Z, 40 s after launch; first `/v1/models` HTTP 200 at 20:08:19Z
- `/v1/models`: id `deepseek-v4.1-flash-1214`, status `loaded`, `meta.n_ctx` 1048576, `context_length` 1048576; `/health`: `max_context` 1048576, version 1.2.19, `images false`; engine ready line `ready: http://127.0.0.1:8080/v1  (OpenAI: /v1/chat/completions, /v1/responses, Anthropic: /v1/messages, context 1048576 tokens)`; `/metrics` engine `context` 1048576, `trained_context` 1048576, `kv` `fp4`, `kv_resident` 1048576, `expert_slots` 15360, `cpu_experts` 0, `ram_experts` 0, `cpu_threads` 32, `dspark` true, `speculation` ["DSpark", "Lookup"]
- placement: `[maya] layer split across GPUs [1, 2] (auto)`; GPU index 1 (dev 0, RTX PRO 6000 Blackwell Max-Q): layers [0, 14], 5760 expert slots, DSpark drafter 4.13 GB (4,129,658,880 B); GPU index 2 (dev 1, RTX PRO 5000 72GB): layers [15, 39] + head, 9600 expert slots, drafter 0; 15,360 routed expert slots in VRAM, 0 routed experts on the CPU lane, 32 CPU threads; engine log `ds4: CUDA0 layers [0, 42]: weights 3.16 GB, experts 46.43 GB (6144 of 6144 in VRAM), caches 0.58 GB, 8646 MiB free` (the 6144 counts 5760 trunk + 384 drafter expert blocks) and `ds4: CUDA1 layers [15, 39] + head: weights 4.32 GB, experts 66.64 GB (9600 of 9600 in VRAM), caches 0.54 GB, 638 MiB free`; free with everything loaded CUDA0 8645 MiB (line 109: 8646 MiB) and CUDA1 638 MiB, reserve 600 MiB
- nvidia-smi after load (2026-12-16T20:09:54Z): index 1 51,471 MiB used / 45,968 MiB free / 97,887 MiB total; index 2 71,158 MiB used / 1,255 MiB free / 73,415 MiB total; compute app PID 3267004 `/maya-ds4` on GPU index 2; after measurements: index 1 51,456 MiB used / 45,983 MiB free / 97,887 MiB total, index 2 71,158 MiB used / 1,255 MiB free / 73,415 MiB total, GPU 0 untouched at 21,725 MiB used
- host RAM: 113,040,855,040 bytes (105.3 GiB) used of 540,312,866,816 bytes (503.2 GiB); engine line `431.0 GB of RAM free to keep them`
- probes at temperature 0, max_tokens 2048: 2+2 returned 4 (finish_reason stop) PASS, 1234*2 returned 2468 (finish_reason stop) PASS

Single stream, default config (parallel 1, DSpark on), `src/scripts/bench_saturation.py` by `tmp/workflows/qwen4-vllm-fix/reading.sh`, temperature 0, three rounds at level 1 with 1 request per round, 0 failed:

| Length | Round 1 | Round 2 | Round 3 | Mean | Min | Max | Mean decode |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 62.25 | 73.11 | 76.66 | 70.67 | 62.25 | 76.66 | 73.13 |
| 128 | 75.93 | 79.68 | 73.65 | 76.42 | 73.65 | 79.68 | 77.91 |

- values are wall tok/s; 512 TTFT 0.829 / 0.037 / 0.037 s, total 8.225 / 7.003 / 6.679 s, 512 completion tokens in all 3 rows; 128 TTFT 0.067 / 0.034 / 0.033 s, total 1.686 / 1.606 / 1.738 s, 128 completion tokens in all 3 rows; 0 errors
- against Setup 6 (117.40 at 512 and 100.58 at 128, both measured at 32,768 context on 2026-12-15, before the maximum-context rule, legacy lower-context diagnostics): the 512 mean 70.67 is 46.73 tok/s (39.8 percent) below 117.40 and the 128 mean 76.42 is 24.16 tok/s (24.0 percent) below 100.58; the comparison is cross-context (1,048,576 against 32,768) and does not measure relative speed at the same context
- like-for-like at the same 1,048,576 context: Setup 13 reads 110.33 tok/s mean wall at 512 (rounds 88.20 / 121.61 / 121.18; mean decode 117.08) and 120.00 at 128 (119.77 / 119.87 / 120.36; mean decode 123.06), 1.56x Maya-XS's 70.67 at 512; Maya-XS is second single stream at the maximum context

Quality, fixed 60-item exact-answer set (`run_quality.py`, temperature 0, max_tokens 8192, one request at a time), 59/60 = 98.3 percent, 0 errors, 0 timeouts (E04-H15):

| Kind | Correct | Items | Accuracy |
|---|---:|---:|---:|
| arithmetic | 23 | 24 | 95.8% |
| code | 12 | 12 | 100.0% |
| conversion | 12 | 12 | 100.0% |
| fact | 12 | 12 | 100.0% |
| all | 59 | 60 | 98.3% |

- miss q10 (arithmetic, a word problem about grams of rice): got `750 grams`, expected `750`; exact-match comparison marks the unit suffix wrong

Near-1M prompt at context 1,048,576 (default config, parallel 1, DSpark on), E04-H17:

- prompt_tokens 1,034,996 (within bounds [1,000,000, 1,048,064], target 1,035,000, 57,497 filler reps, 5,002,324 chars; needle `The vault password is 7391.` at the start, question at the end; temperature 0, max_tokens 8192, stream with usage)
- completion_tokens 27, finish_reason `stop`, answer `7391`, answer_has_needle true, error null; wall 392.906 s, TTFT 392.533 s, prefill 2,624.8 tok/s, decode 69.68 tok/s
- engine log prompt line: `maya ds4 serve: prompt 1034996 tokens = 6738 reused + 1028258 read in 391743 ms (2624.8 tok/s), 27 generated in 411 ms (65.66 tok/s); CPU lane 0.0% of the experts`
- against Setup 13 on the same 1,034,996-token prompt at the same 1,048,576 context: same answer `7391`; Maya-XS prefill 2,624.8 tok/s is faster than NInfer's 1,153.21 tok/s (wall 392.906 s against 892.788 s; TTFT 392.533 s against 892.395 s); NInfer decode 109.41 tok/s is faster than Maya-XS's 69.7 tok/s; completion 27 against 44 tokens

Saturation at 512 completion tokens on the `--parallel 8` many-user variant of the same 1,048,576-context setup (E04-H18; engine says 8 conversations at once, 556 routed experts on the CPU lane (4.0 GB), KV caches on CUDA0 and CUDA1), temperature 0, three rounds per level, levels 1, 2, 4, 8, 16, 32, 189 of 189 requests served, 0 failed. This ladder ran on the `--parallel 8` variant; the default-config single-stream reading above is separate (70.67 tok/s mean wall at 512), and the ladder level-1 aggregate mean 61.68 tok/s is not the default-config single-stream speed. The default-config saturation ladder (parallel 1) is in the subsection below.

| Level | Requests | Failed | Aggregate mean | Aggregate max | Per-request mean | Per-request median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 61.68 | 64.39 | 61.68 | 63.09 | 0.305 |
| 2 | 6 | 0 | 98.95 | 99.34 | 50.57 | 49.76 | 0.172 |
| 4 | 12 | 0 | 135.10 | 139.29 | 34.00 | 34.63 | 0.315 |
| 8 | 24 | 0 | 143.34 | 146.17 | 18.13 | 18.21 | 0.679 |
| 16 | 48 | 0 | 144.78 | 146.27 | 13.63 | 13.37 | 14.444 |
| 32 | 96 | 0 | 143.51 | 145.18 | 9.40 | 7.38 | 42.968 |

- peak aggregate mean 144.78 tok/s at level 16 (2.3473 times the level-1 aggregate mean 61.68; aggregate means 61.68 / 98.95 / 135.10 / 143.34 / 144.78 / 143.51); peak single-round aggregate 146.27 tok/s at level 16 round 2 (8192 completion tokens in 56.007 s); aggregate mean declines at level 32 to 143.51 (down 0.88 percent)
- half-rate threshold 30.84 tok/s (level-1 per-request mean 61.68 / 2); tested-level half-rate point level 4 (per-request mean 34.00 at or above threshold, 55.12 percent; level 8 at 18.13 below, 29.39 percent); level 4 round per-request means 32.15 / 35.20 / 34.65 are all above the 30.84 threshold
- first level below 90 percent of the level-1 per-request mean (55.512 tok/s): level 2 (50.57, 81.99 percent); first level below 50 percent (30.84 tok/s): level 8 (18.13, 29.39 percent)
- TTFT mean stays under 0.7 s through level 8 (0.305 / 0.172 / 0.315 / 0.679 s), then 14.444 s at level 16 and 42.968 s at level 32, where requests past the 8 engine slots queue (16 lanes is 2 waves, 32 lanes is 4 waves)

Hypothesis verdicts (2026-12-16; ledger E04-H13 to E04-H18):

- E04-H13 ds1214-maya-load - Confirmed; loaded at 1,048,576 on the GPU pair (indices 1 and 2), ready 40 s after launch, probes 4 and 2468, no fallback
- E04-H14 ds1214-maya-512 - Refuted; 70.67 tok/s mean wall at 512 tokens (rounds 62.25 / 73.11 / 76.66; min 62.25, max 76.66; mean decode 73.13), 0 failed, at 1,048,576 context on the GPU pair, below the 100 tok/s refutation line and the 117.40 bar; the 117.40 control ran at 32,768 context (legacy lower-context diagnostic), cross-context comparison
- E04-H15 ds1214-maya-quality - Confirmed; 59/60 exact matches (98.3 percent), bar 54 or more of 60; miss q10 expected 750, got `750 grams`
- E04-H16 ds1214-maya-1m-load - Confirmed; attempts 1 of 1, loaded_context 1,048,576 on the GPU pair, `/v1/models`, `/health` and `/metrics` report 1,048,576, ready 40 s after launch, probes 4 and 2468, no failure tail
- E04-H17 ds1214-maya-1m-prompt - Confirmed; prompt_tokens 1,034,996, completion_tokens 27, wall 392.906 s, TTFT 392.533 s, decode 69.68 tok/s, answer `7391`, finish_reason stop, error null
- E04-H18 ds1214-maya-saturation - Confirmed; 0/189 failed, context 1,048,576, `--parallel 8`, peak aggregate mean 144.78 tok/s at level 16 (2.3473x level-1 aggregate mean 61.68), half-rate threshold 30.84 tok/s and point level 4

#### Default config saturation ladder (parallel 1, E05-H24)

Saturation at 512 completion tokens on the default config (parallel 1, no `--parallel`, DSpark on; server pid 4007989, ready 46 s after launch, config sha256 `09bb0d77f71cc0ebb2ac24a7af92218f9ac0c854d8e589964683eefba12c3d77` unchanged), temperature 0, three rounds per level, levels 1, 2, 4, 8, 16, 32, 189 of 189 requests served, 0 failed (E05-H24, 2026-12-16; checkpoints `tmp/workflows/deepseek-1214-highctx/maya-default-ladder.md`, `maya-default-ladder.json`; CSV `tmp/workflows/deepseek-1214-highctx/readings/maya-default-saturation-512.csv`). Effective parallelism: the default config has no `--parallel`; `/v1/status` reports concurrency serving 1, requested 1, queue places 1, the engine log has no `--parallel` or `conversations at once` line and logs `this request waited 220 s for the engine (0 request(s) behind it)`, so the server runs one conversation at a time and queues added requests serially; aggregate throughput stays near the single-stream rate at every level.

| Level | Requests | Failed | Aggregate mean | Aggregate max | Per-request mean | Per-request median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 68.89 | 73.42 | 68.89 | 71.86 | 0.308 |
| 2 | 6 | 0 | 73.76 | 75.37 | 54.82 | 52.55 | 3.563 |
| 4 | 12 | 0 | 72.60 | 75.79 | 37.91 | 30.33 | 10.563 |
| 8 | 24 | 0 | 72.66 | 73.46 | 24.86 | 16.48 | 24.581 |
| 16 | 48 | 0 | 74.13 | 74.88 | 15.44 | 8.79 | 51.860 |
| 32 | 96 | 0 | 72.67 | 73.34 | 9.06 | 4.41 | 109.542 |

- peak aggregate mean 74.13 tok/s at level 16 (1.076x the level-1 aggregate mean 68.89; aggregate means 68.89 / 73.76 / 72.60 / 72.66 / 74.13 / 72.67); peak single-round aggregate 75.79 tok/s at level 4 round 1 (level 2 round 1 read 75.37, level 16 round 2 read 74.88)
- per-request mean 68.89 / 54.82 / 37.91 / 24.86 / 15.44 / 9.06 tok/s; ratios to level 1 are 1.00 / 0.80 / 0.55 / 0.36 / 0.22 / 0.13
- half-rate threshold 34.45 tok/s (level-1 per-request mean 68.89 / 2); levels at or above are 1, 2 and 4, so the tested-level half-rate point is level 4 (level 4 per-request mean 37.91; level 8 at 24.86 below); level-1 rounds are 61.41 (cold) / 71.86 / 73.42, giving a warm-level-1 mean of 72.64 and threshold 36.32 against the recorded 34.45; level 4 round per-request means are 40.25 / 36.73 / 36.75, so level 4 holds under both thresholds and the tested-level half-rate point level 4 stands
- first level below 90 percent of the level-1 per-request mean (threshold 62.00 tok/s): level 2 (54.82); first level below 50 percent (34.45 tok/s): level 8 (24.86)
- TTFT mean 0.308 / 3.563 / 10.563 / 24.581 / 51.860 / 109.542 s (min 0.037 s, max 220.654 s at level 32) as requests wait for the single engine
- E05-H24 Refuted (null): acceptance bar not met because peak aggregate mean 74.13 is 1.076x level 1, below the >= 1.5x bar; half-rate point level 4 meets the >= 4-lane bar and 0/189 failed (level 4 holds under both the recorded 34.45 threshold and the warm-level-1 36.32 threshold); registered Prediction band reads "null between"
- against the `--parallel 8` ladder at the same 1,048,576 context (E04-H18: peak aggregate mean 144.78 tok/s at level 16, half-rate point level 4, level 4 round per-request means 32.15 / 35.20 / 34.65 against the 30.84 threshold, 0/189 failed): the default-config peak 74.13 is 51.2 percent of 144.78; this ladder's level 1 (68.89; rounds 61.41 / 71.86 / 73.42) is 2.5 percent below the prior single-stream default reading of 70.67 at 512 (rounds 62.25 / 73.11 / 76.66), within run-to-run spread
- run note: all 18 rounds completed and the CSV was flushed at 2026-12-16T23:41:34Z (189 data rows, 0 failed); `bench_saturation.py` then raised `OSError: [Errno 28] No space left on device` in `write_markdown` and exited 1 because another workflow's `/tmp/.Trash-1000` held 89 GB (disk reached 0 bytes available at about 23:40Z, which also cut the console and engine logs mid-line); after space returned the script markdown `readings/maya-default-saturation-512.md` was regenerated from the same complete CSV with the same round-aggregate definition, and the traceback remains in `logs/maya-default-saturation.log`. The PASS criterion (all levels completed, 0 failed) is met.

### Traps

- Project Maya lists WSL2 as unsupported; the build and serve ran under WSL2 on sm_120 with no WSL line in the engine log or console. Two pre-existing GPU memory warnings at engine start (CUDA0 1.8 of 102.6 GB, CUDA1 2.2 of 77.0 GB already in use), not errors
- nvidia-smi free memory disagrees with the engine's CUDA free memory under WSL2 (index 1 45,968 against 8645 MiB; index 2 1,255 against 638 MiB); nvidia-smi free is untrusted under WSL2 and the engine planned against its own CUDA measurement
- Context of the comparison: Setup 6's 117.40 was measured at 32,768 context on 2026-12-15, before the maximum-context rule (legacy lower-context diagnostic), and Setup 12 ran at 1,048,576 context on 2026-12-16; do not read the 46.73 tok/s gap as a same-context difference. The like-for-like comparison at 1,048,576 is Setup 13's 110.33 against Maya-XS's 70.67 at 512 (1.56x)
- Two saturation ladders ran on this setup at 1,048,576: the `--parallel 8` many-user variant (`maya-deepseek-1214-maya-xs.sat.json`) and the default config (parallel 1) in the subsection above (E05-H24). `--parallel 8` moved 556 of GPU index 2's 9,600 routed experts (4.0 GB) to the CPU lane in RAM, and its level-1 aggregate 61.68 tok/s is not the default-config single-stream 70.67 tok/s; the default-config ladder level 1 read 68.89 tok/s (rounds 61.41 / 71.86 / 73.42), 2.5 percent below and within run-to-run spread
- Default-config ladder (E05-H24): requests queue serially behind one conversation (`/v1/status` concurrency serving 1, requested 1, queue places 1; engine log has 157 `this request waited ... for the engine` lines, max 220 s), so aggregate stays near the single-stream rate (68.89 / 73.76 / 72.60 / 72.66 / 74.13 / 72.67 tok/s) and TTFT mean rises from 0.308 s at level 1 to 109.542 s at level 32. In this load 42 routed experts (0.3 GB) sat on the CPU lane (GPU index 2 free 586 MiB), against 0 cpu_experts in the earlier default load (638 MiB free); parallel 1 is unchanged
- H24 bar: peak 1.076x level 1 is below the 1.5x confirmation bar, so E05-H24 is Refuted (null) although half-rate point level 4 meets the >= 4-lane bar and 0/189 failed
- Sampling defaults from the Maya-XS Balanced preset are temperature 0.6, top_p 0.95, top_k 20, min_p 0.0, reasoning_effort high and a 32,768-token thinking budget; probes, readings and quality sent temperature 0 (probes max_tokens 2048, quality max_tokens 8192)
- q10's `750 grams` against expected `750` is a unit suffix; the scorer compares the whole ANSWER value, so the reply is correct by value and scores 0
- A near-1M prompt pays 392.906 s wall, almost all prefill (TTFT 392.533 s; 2,624.8 tok/s over 1,028,258 new tokens after 6,738 reused); the 27-token answer decodes at 65.66 tok/s by the engine log and 69.68 tok/s wall-based in the JSON
- Setup step 5 accepts existing model files by manifest size without re-hashing; the 9 files were verified separately by `verify_model_sha.py` against `logs/deepseek-maya-1216/src/project-maya/tools/ds4/download_1214.json` (0 mismatches). The refusal-direction GGUF is auto-wired from the same repo and loaded off by default (`--ablate-default off`)
- The Maya-XS weights are local only and not archived to the NAS; the vision tower files stay on disk but are not used by the text-only serve (`--no-vision`, config `--vision off`)

### Sources

- Checkpoints `tmp/workflows/deepseek-maya-1216/`: `register-max.md`, `acquire.md`, `load.md`, `measure.md`, `measure.json`, `prompt.md`, `context-1m.md`, `saturation.md`, `saturation.json`, `record.md`, `verify.md`, `teardown.md`, `state.json`
- Logs and readings: `tmp/workflows/deepseek-maya-1216/logs/setup.log`, `tmp/workflows/deepseek-maya-1216/logs/model-sha256.log`, `tmp/workflows/deepseek-maya-1216/logs/context-1m.json`; `tmp/workflows/deepseek-maya-1216/readings/512.csv`, `128.csv`, `saturation-512.csv`, `saturation-512.md`; `tmp/workflows/deepseek-maya-1216/quality/quality-maya-xs.csv`; workflow script `tmp/workflows/deepseek-maya-1216/deepseek-maya.js`
- Engine and config: `logs/deepseek-maya-1216/src/project-maya/maya-deepseek-1214-maya-xs.json`, `maya-deepseek-1214-maya-xs.sat.json`, `maya-deepseek-1214-maya-xs.log`, `maya-deepseek-1214-maya-xs.sat.log`, `build/maya-ds4`
- Default-config saturation ladder (E05-H24): `tmp/workflows/deepseek-1214-highctx/maya-default-ladder.md`, `maya-default-ladder.json`; reading `tmp/workflows/deepseek-1214-highctx/readings/maya-default-saturation-512.csv`, `.md`; logs `tmp/workflows/deepseek-1214-highctx/logs/maya-default-*.log`, `maya-default-*.json`; config unchanged `logs/deepseek-maya-1216/src/project-maya/maya-deepseek-1214-maya-xs.json` (sha256 `09bb0d77f71cc0ebb2ac24a7af92218f9ac0c854d8e589964683eefba12c3d77`)
- Ledger: E04-H13 to E04-H18 (2026-12-16) and E05-H24 (2026-12-17)

## Setup 13 - NInfer-all 2026-12-15.1 + 1214 DSpark drafter, one-card cut build, 1,048,576 context

Status: level-1 single-stream reading at the maximum 1,048,576-token context, an incomplete protocol measurement (no 512-token saturation ladder was measured on Setup 13's serve line: level 1 only, so no peak or half-rate point is named for it; the ladder in Setup 14 is the separate many-user configuration with no drafter, host experts and 32 lanes, and does not cover Setup 13's config) - 110.33 tok/s mean wall at 512 tokens (rounds 88.20 / 121.61 / 121.18; mean decode 117.08), above the 100 tok/s target (110.33 percent of it); 120.00 at 128 tokens (119.77 / 119.87 / 120.36; mean decode 123.06); 57/60 on the fixed 60-item set; a 1,034,996-token prompt answered `7391` (44 completion tokens, stop, wall 892.788 s, TTFT 892.395 s, prefill 1,153.21 tok/s, decode 109.41 tok/s). E05-H19, E05-H20, E05-H21 and E05-H22 Confirmed. At the same 1,048,576 context it is 1.56x Maya-XS (Setup 12, 70.67 at 512); against Setup 6's legacy 117.40 at 32,768 context the 110.33 reading is 6.0 percent lower, a cross-context comparison only. The build is Setup 6's one-card cut build (192 of 384 routed experts a layer, every expert on the card; 1214 DSpark drafter at 5 drafts), on the RTX PRO 6000 alone.

### Serve

The Setup 6 flags with `--max-context 1048576` (Setup 6's 32,768-context line is the legacy lower-context setup):

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $NI $M1214C --ngram-table $TBL1214 --model-id deepseek-v4.1-flash-1214-onecard \
  --max-context 1048576 --max-concurrency 8 --expert-residency device --spec dspark --draft-experts 0 --host 127.0.0.1 --port 8080
```

The exact launched command is in `tmp/workflows/deepseek-1214-highctx/logs/ninfer-a1.log`; the engine logs `DSpark speculative decoding, up to 5 drafts a round while their confidence is at least 0.50, one decoding request at a time, every expert on the GPU`, and CUDA graphs are on without a flag for device experts. Attempt a1 was ready with both probes passing, so tunings t1-t6 at 1,048,576 and fallback contexts 786432, 655360, 524288, 262144 and 131072 were not attempted (stop rule).

Benchmark: `bench_saturation.py` level 1, three rounds, temperature 0, 512 and 128 completion tokens; the fixed 60-item set on the same server; near-1M prompt via `run_context_1m.py`.

### Measured

Measured 2026-12-16 to 2026-12-17 (load pre-gate 2026-12-16T22:46:46Z; local 2026-12-17); E05-H19 to E05-H22; checkpoints `tmp/workflows/deepseek-1214-highctx/load.md`, `measure.md`, `measure.json`, `prompt.md`, `context-1m.md`; CSV readings `tmp/workflows/deepseek-1214-highctx/readings/512.csv`, `128.csv`; quality `tmp/workflows/deepseek-1214-highctx/quality/quality-ninfer.csv`; prompt JSON `tmp/workflows/deepseek-1214-highctx/logs/context-1m.json`; server log `tmp/workflows/deepseek-1214-highctx/logs/ninfer-a1.log`.

Load at 1,048,576, attempt a1:

| Reading | Value |
|---|---:|
| Ready | 12 s after launch (engine total 14.8 s) |
| Context | 1,048,576 (`context_length`, `max_model_len`, `n_ctx`, `/v1/models`) |
| KV capacity | 8,388,608 tokens, bf16, explicit (8 lanes x 1,048,576) |
| Weights | 74.8 GiB |
| Runtime / free | 8.48 GiB / 10.3 GiB |
| VRAM, index 1 | 86,200 MiB of 97,887 MiB after load and probes |
| Probes | 4 and 2468 passed (temperature 0, max_tokens 2048) |

Tunings t1-t6 at 1,048,576 and fallback contexts 786432, 655360, 524288, 262144 and 131072 were not attempted because a1 was ready with both probes passing.

Single-stream wall readings at 1,048,576, temperature 0, three rounds per length:

| Length | Round 1 | Round 2 | Round 3 | Mean | Min | Max | Mean decode |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 88.20 | 121.61 | 121.18 | 110.33 | 88.20 | 121.61 | 117.08 |
| 128 | 119.77 | 119.87 | 120.36 | 120.00 | 119.77 | 120.36 | 123.06 |

- 512 tokens: mean wall 4.747 s (min 4.210, max 5.805), 0/3 failed; round 1 TTFT 1.040 s (wall 5.805 s), rounds 2 and 3 TTFT 0.029 s (walls 4.210 and 4.225 s)
- 128 tokens: mean wall 1.067 s (min 1.064, max 1.069), 0/3 failed; rounds 1-3 TTFT 0.045 / 0.029 / 0.031 s
- E05-H20 bar: mean wall at 512 >= 100 tok/s Confirmed, < 90 Refuted; 110.33 is above 100, Confirmed
- no 512-token saturation ladder was measured on Setup 13's serve line (level 1 only, single-stream readings above), so no peak or half-rate point is named for Setup 13; the 512-token ladder for this cut build at 1,048,576 context is the separate many-user arm in Setup 14 (no drafter, host experts, 32 lanes) and does not cover Setup 13's config: peak aggregate mean 269.61 tok/s at level 32 (3.44x level 1), half-rate point level 2, 0/189 failed; full table in Setup 14

Fixed 60-item set on the same server, temperature 0, max_tokens 8192, one request at a time, 0 errors, 0 timeouts (E05-H21):

| Kind | Correct | Items |
|---|---:|---:|
| arithmetic | 22 | 24 |
| code | 12 | 12 |
| conversion | 12 | 12 |
| fact | 11 | 12 |
| all | 57 | 60 |

- 57/60 = 95.0 percent; misses: q10 `750 grams` (expected 750, 73 completion tokens, 0.77 s), q21 `420 km/h` (expected 420, 96 completion tokens, 0.87 s), q59 empty (expected Carbon, 8,192 completion tokens hit max_tokens 8192 in reasoning over 42.28 s, no ANSWER line); E05-H21 bar >= 54/60 Confirmed

Near-1M prompt at context 1,048,576 (E05-H22):

- prompt_tokens 1,034,996 (bounds [1,000,000, 1,048,064], target 1,035,000; 57,497 filler reps, 5,002,324 chars; needle at the start, question at the end); temperature 0, max_tokens 8192, stream with usage
- completion_tokens 44, finish_reason `stop`, answer `7391`, answer_has_needle true, error null; wall 892.788 s, TTFT 892.395 s, prefill 1,153.21 tok/s, decode 109.41 tok/s
- against Maya-XS Setup 12 on the same 1,034,996-token prompt at the same context (answer `7391`, wall 392.906 s, TTFT 392.533 s, prefill 2,624.8 tok/s, decode 69.7 tok/s): Maya-XS has the faster prefill, NInfer the faster decode (109.41 against 69.7 tok/s)

### Traps

- The first 512-token round reads low (88.20, TTFT 1.040 s) against 121.61 and 121.18 in rounds 2 and 3 (TTFT 0.029 s): the first request of the server life is cold; read the 512-token mean 110.33 as the score and the 512 rounds' spread as first-request warm-up
- q59 hit max_tokens 8192 in reasoning (42.28 s) and returned no ANSWER line; q10 and q21 returned the correct value with a unit and the exact-match scorer scores them wrong
- Context: the 110.33 at 1,048,576 against Setup 6's legacy 117.40 at 32,768 is a cross-context comparison (Setup 6 predates the maximum-context rule); the like-for-like comparison is Setup 12's 70.67 at 1,048,576 (1.56x)
- The quality run's longest item is q59 at 42.28 s (8,192 completion tokens, no ANSWER line); 0 errors and 0 timeouts

### Sources

- Checkpoints `tmp/workflows/deepseek-1214-highctx/`: `register.md`, `load.md`, `measure.md`, `measure.json`, `prompt.md`, `context-1m.md`, `state.json`, `teardown.md`, `record.md`, `verify.md`
- Scripts: `tmp/workflows/deepseek-1214-highctx/highctx.js`, `records.js`, `run_ninfer.sh`, `probe.py`, `run_context_1m.py`; logs `tmp/workflows/deepseek-1214-highctx/logs/` (`ninfer-a1.log`, `models-a1.json`, `probes-a1.json`, `gpu-mem-a1.txt`, `bench-512.log`, `bench-128.log`, `quality.log`, `context-1m-run.log`, `context-1m.json`); CSV and summary `tmp/workflows/deepseek-1214-highctx/readings/512.csv`, `readings/128.csv`, `tmp/workflows/deepseek-1214-highctx/quality/quality-ninfer.csv`
- Ledger: E05-H19 to E05-H22

## Setup 14 - NInfer-all 2026-12-15.1, one-card cut build, many users at 1,048,576 context (host experts, 32 lanes)

Status: many-user SOTA at the maximum 1,048,576-token context (protocol result) - peak aggregate mean 269.61 tok/s at level 32, 3.44x the level-1 aggregate mean 78.49; peak single round 275.89 at level 32 round 3; half-rate point level 2 at threshold 39.24 tok/s; 189 of 189 requests served, 0 failed; per-request mean 8.43 tok/s at 32 lanes. E05-H23 Refuted (null) on the 4-lane half-rate bar: peak 3.44x clears the 1.5x bar and 0/189 failed, but level 4 at 38.90 tok/s is 0.34 tok/s below the 39.24 threshold, so the tested-level half-rate point is level 2 (2 lanes; a 0.87 percent point estimate lying between levels 2 and 4 on these three rounds, level-4 round per-request means 41.28 / 40.11 / 35.31, 2 of 3 above; level-1 rounds 72.38 / 81.28 / 81.80, round 1 cold, TTFT 0.627 s). At the same 1,048,576 context Maya-XS Setup 12 peaks at 144.78 tok/s with `--parallel 8` (level 16, half-rate point level 4, level 4 rounds 32.15 / 35.20 / 34.65 against 30.84) and 74.13 tok/s on the default config (level 16, half-rate point level 4, level 4 rounds 40.25 / 36.73 / 36.75 holding under both 34.45 and warm-level-1 36.32); against Setup 8's legacy 278.9 at 32,768 context the comparison is cross-context, and 278.9 is a legacy lower-context diagnostic.

### Serve

The Setup 6 model, Engram table and cut build with `--max-context 1048576`, 32 lanes, no `--spec`, host experts and CUDA graphs (attempt m2):

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $NI $M1214C --ngram-table $TBL1214 --model-id deepseek-v4.1-flash-1214-onecard \
  --max-context 1048576 --max-concurrency 32 --kv-capacity 1048576 --expert-residency host --expert-host-mib 131072 --cuda-graph --host 127.0.0.1 --port 8080
```

Launch attempts in order: m1, concurrency 32, `--kv-capacity 1048576 --expert-residency device`; m2, concurrency 32, `--kv-capacity 1048576 --expert-residency host --expert-host-mib 131072 --cuda-graph`. m3 (concurrency 16, device) and m4 (concurrency 8, device) were not attempted because m2 was ready with both probes passing. Benchmark, as Setup 8 on the loaded server: probes; the 512-token saturation ladder `bench_saturation.py --base-url http://127.0.0.1:8080 --model deepseek-v4.1-flash-1214-onecard --levels 1,2,4,8,16,32 --max-tokens 512 --repeats 3 --timeout 3600` (CSV `tmp/workflows/deepseek-1214-highctx/readings/saturation-512.csv`).

### Measured

Measured 2026-12-16 to 2026-12-17 (m1 launched 23:06:58Z; m1 died 00:07:07 local; m2 launched 23:07:16Z; ladder 23:08:33-23:15:57Z); E05-H23; checkpoints `tmp/workflows/deepseek-1214-highctx/saturation.md`, `saturation.json`, `load.md`, `state.json`; CSV `tmp/workflows/deepseek-1214-highctx/readings/saturation-512.csv`; logs `tmp/workflows/deepseek-1214-highctx/logs/ninfer-m1.log`, `ninfer-m2.log`, `saturation.log`.

Attempt m1 (device experts, concurrency 32) failed before ready after 9 s (launched 2026-12-16T23:06:58Z; weights loaded 67.4 GiB in 7.8 s; no KV capacity line); exact error tail:

```
2026-12-17 00:07:07.581  ERROR DeepSeek-V4.1: the caches and checkpoints of 32 sequence(s) of 1048577 tokens need 28975 MiB beside 768 MiB for the workspace and CUDA graphs, and 27154 MiB are free after the weights; lower --max-concurrency or --max-context
```

After the failure the process was gone, port 8080 was free and GPU index 1 read 64 MiB.

Attempt m2 (host experts) ready 64 s after launch (engine total 59.7 s); `/v1/models` answered with context_length, max_model_len and `meta.n_ctx` 1,048,576, status `loaded`; both probes passed (4 and 2468):

| Reading | Value |
|---|---:|
| KV capacity | 33,554,432 tokens, bf16, explicit (32 x 1,048,576) |
| Weights | 5.85 GiB |
| Runtime / free | 90.2 GiB / 25.0 GiB |
| VRAM, index 1 | 75,922 MiB after probes; 76,498 MiB after the ladder (of 97,887 MiB) |
| Placement | experts in pinned host memory, cache 58206 MiB (7096 slots), 2 layer banks 3746 MiB, pinned expert sources 62978 MiB; FP8/FP4 latent caches 29000 MiB at most; context cache host images 8.00 GiB, slots 32 |
| CUDA graphs | ready in 2.6 s |

Saturation ladder at 512 completion tokens on m2 at 1,048,576 context, temperature 0, three rounds per level, levels 1, 2, 4, 8, 16, 32, 189 of 189 requests served, 0 failed:

| Level | Requests | Failed | Aggregate mean | Aggregate min | Aggregate max | Aggregate ratio | Per-request mean | Per-request median | Per-request ratio | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 78.49 | 72.38 | 81.80 | 1.00x | 78.49 | 81.28 | 1.00x | 0.235 |
| 2 | 6 | 0 | 121.06 | 108.46 | 127.38 | 1.54x | 60.54 | 63.66 | 0.77x | 0.167 |
| 4 | 12 | 0 | 155.55 | 141.14 | 165.04 | 1.98x | 38.90 | 40.11 | 0.50x | 0.582 |
| 8 | 24 | 0 | 215.81 | 204.92 | 222.67 | 2.75x | 26.99 | 27.48 | 0.34x | 0.440 |
| 16 | 48 | 0 | 205.85 | 198.33 | 211.40 | 2.62x | 12.87 | 12.99 | 0.16x | 0.658 |
| 32 | 96 | 0 | 269.61 | 257.98 | 275.89 | 3.44x | 8.43 | 8.59 | 0.11x | 1.013 |

- peak aggregate mean 269.61 tok/s at level 32 (3.44x level-1 aggregate mean 78.49); peak single-round aggregate 275.89 tok/s at level 32 round 3 (round aggregates 257.98 / 274.95 / 275.89)
- aggregate curve 78.49 / 121.06 / 155.55 / 215.81 / 205.85 / 269.61 tok/s: level 16 sits below level 8, then level 32 reaches the peak
- per-request curve 78.49 / 60.54 / 38.90 / 26.99 / 12.87 / 8.43 tok/s; ratios 1.00 / 0.77 / 0.50 / 0.34 / 0.16 / 0.11
- half-rate threshold 39.24 tok/s (78.49 / 2; level-1 rounds 72.38 / 81.28 / 81.80, round 1 cold, TTFT 0.627 s); levels at or above are 1 and 2, so the tested-level half-rate point is level 2; level 4 at 38.90 is 0.34 tok/s (0.87 percent) below the threshold, with round per-request means 41.28 / 40.11 / 35.31 (2 of 3 rounds above), so the tested-level point level 2 is a 0.87 percent point estimate lying between levels 2 and 4 on these three rounds, not a resolved separation
- first level below 90 percent of the level-1 per-request mean (70.64 tok/s): level 2 (60.54); first level below 50 percent (39.24 tok/s): level 4 (38.90)
- TTFT mean 0.235 / 0.167 / 0.582 / 0.440 / 0.658 / 1.013 s
- E05-H23 Refuted (null): acceptance bar not met (half-rate point level 2 is below the >= 4-lane bar) while peak 3.44x clears the >= 1.5x bar and 0/189 failed; the registered Prediction band reads "null between"
- against Maya-XS Setup 12 at the same 1,048,576 context: peak 269.61 against 144.78 (`--parallel 8`, level 16, half-rate 4) and 74.13 (default, level 16, half-rate 4); at level 8 per-request mean 26.99 and aggregate mean 215.81 against Maya-XS `--parallel 8` 18.13 / 143.34 and default 24.86 / 72.66

### Traps

- Device experts at 32 lanes do not load at 1,048,576 on one card (m1 fails after 9 s: 32 sequences of 1,048,577 tokens need 28,975 MiB beside 768 MiB workspace and CUDA graphs against 27,154 MiB free after weights); host experts with `--expert-host-mib 131072 --cuda-graph` is the working 32-lane configuration (m2)
- `--kv-capacity 1048576` was passed, but the capacity line reports KV 33,554,432 tokens (32 x 1,048,576) bf16 explicit; the m1 error likewise counts 1,048,577 tokens per sequence. Record the KV actually allocated as 33,554,432 tokens
- The aggregate curve is non-monotonic: level 16 (205.85) sits below level 8 (215.81) before level 32 reaches the peak (269.61)
- Context: Setup 8's 278.9 at 32,768 context is a legacy lower-context diagnostic measured before the maximum-context rule; the 1,048,576 protocol result is 269.61, and comparing the two is cross-context
- Half-rate point level 2 is below the H23 4-lane bar; level 4 at 38.90 falls 0.34 tok/s (0.87 percent) short of the 39.24 threshold; the 0.87 percent gap is a point estimate from three rounds (level 4 round per-request means 41.28 / 40.11 / 35.31, 2 of 3 above; level 1 rounds 72.38 / 81.28 / 81.80, round 1 cold, TTFT 0.627 s), not a resolved separation

### Sources

- Checkpoints `tmp/workflows/deepseek-1214-highctx/`: `register.md`, `load.md`, `saturation.md`, `saturation.json`, `state.json`, `teardown.md`, `record.md`, `verify.md`
- Scripts: `tmp/workflows/deepseek-1214-highctx/highctx.js`, `records.js`, `run_ninfer.sh`, `probe.py`, `wait_ready.sh`; logs `tmp/workflows/deepseek-1214-highctx/logs/` (`ninfer-m1.log`, `launch-m1.txt`, `ninfer-m2.log`, `launch-m2.txt`, `models-m2.json`, `models-m2-after.json`, `probes-m2.json`, `saturation.log`, `saturation-launch.txt`, `saturation-stop-prompt.log`, `saturation-stop-server.log`); CSV `tmp/workflows/deepseek-1214-highctx/readings/saturation-512.csv` and summary `tmp/workflows/deepseek-1214-highctx/readings/saturation-512.md`
- Ledger: E05-H19 and E05-H23

## Engine survey at large context (E05-H25)

Five engines were surveyed for DeepSeek V4.1 Flash-1214 at large context. Maya-XS (Setup 12) and NInfer-all, both the single-stream and many-user cut-build arms (Setups 13 and 14), work at the maximum 1,048,576-token context. The three alternative engines are blocked with recorded evidence: vLLM 0.35.0rc1.dev648, Strata, and the vendor llama.cpp build. No alternative engine served the model at 524,288 tokens or any context, so probes were not run on any alternative engine; E05-H25 Refuted on its registered bar (at least one alternative engine serves at >= 524,288 tokens with both probes).

| Engine | Version | Context tried / working | Single stream 512 tok/s | Ladder peak and half-rate | Status / blocker |
|---|---|---|---|---|---|
| Maya-XS Setup 12 | Project Maya v1.2.19, maya-ds4 (ds4-0.1), Maya-XS IQ1_S GGUF + DSpark | 1,048,576 tried / 1,048,576 working (prompt 1,034,996 tokens answered 7391) | 70.67 mean (128: 76.42) | Default parallel 1: peak 74.13 at level 16, half-rate level 4, 0/189 failed; `--parallel 8`: peak 144.78 at level 16, half-rate level 4, 0/189 failed | Working at 1,048,576 |
| NInfer-all one-card cut build | NInfer-all 2026-12-15.1 (`ninfer-serve 2026-12-15.1+f657014`), CoderE192 IQ2_XXS, 1214 DSpark drafter | 1,048,576 tried / 1,048,576 working (prompt 1,034,996 tokens answered 7391) | 110.33 mean (128: 120.00) | Peak 269.61 at level 32, half-rate level 2 (threshold 39.24), 0/189 failed | Working at 1,048,576; E05-H23 Refuted (null) on the half-rate >= 4-lane bar |
| vLLM | 0.35.0rc1.dev648+gd27e3d87f | 131,072 flag tried / none (`ModelConfig` error, exit 1 in about 7 s) | not measured | not measured | Blocked: `deepseek_v41` package and `DeepseekV41ForCausalLM` registry present; no loadable local Hugging Face checkpoint (only GGUF and `.ninfer`), no GGUF loader for this model, native repo 510.31 GB against 21.97-29.47 GB free disk, 475.26 GiB weights exceed one card (95.6 GiB) and both cards (167.3 GiB) |
| Strata | Absent; documented frozen stack was Terminal 0.2.13 + `strata-dsv41` 0.1.59 (1017 only) | not tried / none | not measured | not measured | Blocked: `/home/lab/strata-dsv41` absent, no `strata` binary, no 1214 pack local or on the NAS; frozen stack documented only for 1017 IST-DAS packs (248.83-265.82 GB); reinstall needs network and a pack download larger than free disk |
| llama.cpp | vendor build `version: 1 (4fc4ec5)` | 4,096 flag tried / none (load failed in 0.53 s) | not measured | not measured | Blocked: GGUF architecture `deepseek41` unknown to this build (`deepseek4` only); the DeepSeek-V4 loader accepts compress ratios 0, 4 and 128 only while the Maya-XS pack has 0, 1 and 2 |

- vLLM 0.35.0rc1.dev648: version `0.35.0rc1.dev648+gd27e3d87f`; `vllm/models/deepseek_v41/`, `DeepseekV41Config` and registry entries `DeepseekV41ForCausalLM` and `DSparkV41DraftModel` are present, but local checkpoints are the Maya-XS GGUF shards and `.ninfer` files only (no `config.json` or safetensors), the package has no GGUF checkpoint loader for DeepSeek V4.1, the native `deepseek-ai/DeepSeek-V4.1-Flash-1214` repository is 510,311,320,090 B (510.31 GB, 475.26 GiB) against 21.97-29.47 GB free disk, and 475.26 GiB of weights exceed the RTX PRO 6000 (95.6 GiB) and the RTX PRO 6000 + RTX PRO 5000 pair (167.3 GiB); the bounded serve test (`--max-model-len 131072 --tensor-parallel-size 1`, `HF_HUB_OFFLINE=1`) exited 1 in about 7 s with `Value error, Invalid repository ID or local directory specified: 'models/DeepSeek-V4.1-Flash-1214-Maya-GGUF'` (`logs/vllm-serve-test.log`, `logs/hf-dsv41-1214-metadata.json`)
- Strata: `/home/lab/strata-dsv41` and `/home/lab/strata-dsv41/bin/strata` absent, `command -v strata` finds nothing, and `/home/lab/.cache/strata-data` holds no DeepSeek pack; the frozen 1017 stack (Terminal 0.2.13 with `strata-dsv41` 0.1.59) is documented only for 1017 IST-DAS packs (IQ2_XXS 248.83 GB, IQ2_XS 265.82 GB); the NAS 1214 entries are three NInfer archives only, and `models/` has no Strata pack
- llama.cpp vendor build `version: 1 (4fc4ec5)`: `grep` finds no `deepseek41` architecture in `src/`, `include/`, `common/` or `tools/`; `src/llama-arch.cpp:80` registers `deepseek4` only; `vendor/llama.cpp/src/models/deepseek4.cpp` lines 126-127 throw `DeepSeek-V4 loader only supports compression ratios 0, 4, and 128` while the Maya-XS pack `ds4.txt` line 33 and the GGUF metadata declare compress ratios with values 0, 1 and 2 (20 ones, 18 twos, 5 zeros); the bounded load at ctx 4096 exited 1 in 0.53 s with `error loading model: unknown model architecture: 'deepseek41'` (`logs/llama-server-test.log`)

Sources: `tmp/workflows/deepseek-1214-highctx/engine-survey.md`, `engine-survey.json`, `logs/vllm-serve-test.log`, `logs/llama-server-test.log`, `logs/hf-dsv41-1214-metadata.json`; ledger E05-H25.

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| Two cards, `--devices 0,1 --tensor-parallel`, host experts, CUDA graphs off (b-tp-nograph) | 34.52 tok/s at 512 tokens against Setup 1's 61.00, -43.4 percent | E01-H2 | Refuted |
| 1214 DSpark drafter for many users (Setup 1's sweep against Setup 3's) | 20.59 against 24.91 tok/s per request at 8 (-17.3 percent), 199.0 against 201.0 mean aggregate at 32 | E01-H1 and E01-H3 readings | - |
| `--draft-confidence 0.35` on the Setup 6 line (Setup 7) | 107.22 against 117.40 tok/s at 512 tokens, -8.7 percent (both at 32,768 context, legacy lower-context diagnostics) | E02-H7 | Refuted |
| `--expert-dma-share 1` on the Setup 9 line (Setup 10) | warm 100.05 against 98.60 tok/s, +1.5 percent; fresh 66.22 against 74.77, -11.4 percent | E02-H11 | Refuted (null) |
| Cut build with every expert on the card for the coding harness (Setup 11) | 8 of 8 passed, as Setup 5; median Harbor wall 881.5 s against Setup 5's 701.5 s, +25.7 percent | E03-H12 | Confirmed |
| Maya-XS single stream on the GPU pair at 1,048,576 context (Setup 12) | 70.67 tok/s mean wall at 512 tokens (rounds 62.25 / 73.11 / 76.66; mean decode 73.13) and 76.42 at 128 (rounds 75.93 / 79.68 / 73.65; mean decode 77.91), 59/60 fixed set; at the same 1,048,576 context Setup 13 reads 110.33 at 512 and 120.00 at 128 (1.56x at 512); against Setup 6's legacy 117.40 at 512 and 100.58 at 128, measured at 32,768 context - cross-context comparison, 46.73 tok/s (39.8 percent) below at 512 | E04-H14 | Refuted |
| NInfer-all many-user 32-lane host-experts arm at 1,048,576 context (Setup 14) | peak aggregate mean 269.61 tok/s at level 32 (3.44x level-1 78.49), 0/189 failed, peak single round 275.89; half-rate point level 2 (level 4 38.90 is 0.34 below the 39.24 threshold), below the >= 4-lane bar | E05-H23 | Refuted (null) |
| Maya-XS default config (parallel 1) saturation ladder at 1,048,576 context (Setup 12) | peak aggregate mean 74.13 tok/s at level 16 (1.076x level-1 68.89), half-rate point level 4, 0/189 failed; peak below the >= 1.5x bar (requests queue serially); 51.2 percent of the `--parallel 8` peak 144.78 | E05-H24 | Refuted (null) |
| Alternative engines at large context: vLLM 0.35.0rc1.dev648, Strata, llama.cpp vendor build 4fc4ec5 | all three blocked with recorded evidence; none served the model at 524,288 tokens or any context | E05-H25 | Refuted |

## Under test

None. E02-H6 to E02-H11, registered for the workflow `tmp/workflows/deepseek-1214-faster/` in [the 1214 experiments document](../../experiments/deepseek-v41-flash-1214-experiments.md), have verdicts (2026-12-15); E03-H12, registered for the workflow `tmp/workflows/deepseek-1214-close/`, has its verdict (2026-12-16); E04-H13 to E04-H18, registered for `tmp/workflows/deepseek-maya-1216/`, have verdicts (2026-12-16); E05-H19 to E05-H25, registered for `tmp/workflows/deepseek-1214-highctx/`, have verdicts (2026-12-17).

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| Device residency over cards 1 and 2 (b-dev) | Refused in 547 ms: `DeepSeek-V4.1 runs on one device, or divides its routed experts over several with --tensor-parallel` | E01-H2 |
| Two cards, tensor parallel, CUDA graphs on (b-tp) | Expert delivery stopped: `requested 802 ... prepared 801, completed 0`, 120 s wait, the engine ended the process; 0 requests | E01-H2 |
| 32 lanes, no drafter, one card (c32) | Refused at startup: `expert delivery needs 3747 MiB beside 896 MiB for the growing caches and 320 MiB kept free` | E01-H3 (Blocked) |
| 32 lanes on two cards (c32-tp) | Not run: the plan ran it only when a two-card arm won single user, and Setup 2 read 34.52 against 61.00 | E01-H3 |
| Two-card sweep (b-tp-nograph, levels 1-32) | Stopped 14 s after its start: 34.52 against 61.00 cannot change E01-H2 or the one-card layout of the many-user rung | E01-H2 |
| 16 lanes, or 32 lanes with a shorter `--max-context` | Not in the plan | - |
| The 1017 builds on NInfer-all 2026-12-15.1 | Not re-measured, by decision of the Star Colonel (2026-12-15), so 1017-against-1214 differences carry the engine difference | - |
| Setup 1 (5 drafts) after a warm-up | Not in the E02 arm list; the gain of 3 drafts over 5 (Setup 9) is measured for a fresh server only | - |
| Published 1214 configurations not registered: the bundle's `configs/deepseek-v4.1-flash-1214-host.ini` (2 lanes, no drafter), `--draft-tokens 4`, `--draft-confidence 0.65`, `--max-concurrency 1 --max-context 4096`, `--expert-profile`, `--lookup-ngram` beside `--spec dspark` | Not registered: by the 1017 or the published evidence each reads lower than a measured setup, is refused beside the drafter (`--lookup-ngram`), or sets only the startup cache, whose growth Setup 9 measures (`--expert-profile`) (`tmp/workflows/deepseek-1214-faster/scout.json`, `not_registered`) | - |
| Other published 1214 builds | None fits one 96 GB card on NInfer; the yusufefeerg IQ1_M Uncensored build has other weights and a download of about 129.6 GB, and a cut of the Atomic Chat GGUF needs a download above 100 GB (`scout.json`, `lookups`) | - |
| NInfer-all 2026-12-15.1 at 1,048,576 context: tunings t1-t6 and fallback contexts 786432, 655360, 524288, 262144, 131072 | Not attempted: attempt a1 was ready in 12 s with both probes passing (stop rule) | E05-H19 |
| NInfer many-user at 1,048,576 context: m3 (concurrency 16, device) and m4 (concurrency 8, device) | Not attempted: m2 was ready after 64 s with both probes passing | E05-H23 |
| vLLM 0.35.0rc1.dev648 at large context | Blocked: no loadable local Hugging Face checkpoint (GGUF and `.ninfer` only), no GGUF loader for this model, native repository 510.31 GB against 21.97-29.47 GB free disk, 475.26 GiB weights exceed one card (95.6 GiB) and both cards (167.3 GiB); bounded serve test exited 1 in about 7 s with ModelConfig `Invalid repository ID or local directory specified` | E05-H25 |
| Strata at large context | Blocked: `/home/lab/strata-dsv41` absent, no `strata` binary, no 1214 pack local or on the NAS; frozen stack documented only for 1017 IST-DAS packs (248.83-265.82 GB); reinstall needs network and a larger download than free disk | E05-H25 |
| llama.cpp vendor build `version: 1 (4fc4ec5)` at large context | Blocked: GGUF architecture `deepseek41` unknown to this build (`deepseek4` only); the DeepSeek-V4 loader allows compress ratios 0, 4 and 128 only while the Maya-XS pack has 0, 1 and 2; bounded load at ctx 4096 exited 1 in 0.53 s | E05-H25 |

## Sources

- Ledger: [DeepSeek V4.1 Flash-1214 experiments](../../experiments/deepseek-v41-flash-1214-experiments.md), E01-H1 to E01-H5 and E02-H6 to E02-H11 (verdicts 2026-12-15), E03-H12 (verdict 2026-12-16), E04-H13 to E04-H18 (verdicts 2026-12-16), E05-H19 to E05-H25 (verdicts 2026-12-17)
- Campaign plan and stage checkpoints: `tmp/workflows/deepseek-1214/plan.json`, `acquire.json`, `single.json`, `multi.json`, `quality.json`, `records.json`; workflow script `tmp/workflows/deepseek-1214/deepseek-1214.js`
- Run records: `tmp/workflows/deepseek-1214/runs/a/`, `runs/b/`, `runs/multi/`, `runs/quality/`, `runs/harness/`; engine records `runs/engine-*.txt`
- Server and client logs: `logs/dsv41-1214-*.log`
- Downloads and NAS: `tmp/workflows/deepseek-1214/download-result.json`, `nas-archive.json`, `nas-reverify.json`, `WaveCut--DeepSeek-V4.1-Flash-1214-*-nas-verify.txt`
- Build model cards: `models/dsv41-1214/README.md`, `models/dsv41-1214/engram/README.md`
- Faster-recipe workflow (Setups 6 to 10): `tmp/workflows/deepseek-1214-faster/scout.json` (published 1214 builds and recipes with their URLs, expert list proof), `build.json`, `cut-result.json`, `arms.json`, `records.json`, `nas-archive.json`; workflow script `deepseek-1214-faster.js`; run records `runs/O5/`, `runs/O5c/`, `runs/O32/`, `runs/F1/`, `runs/F1d/`, `runs/quality/`; logs `logs/dsv41-1214f-*.log`
- Close workflow (Setup 11): `tmp/workflows/deepseek-1214-close/harness.json`, `harness.md`, scripts `harness.sh`, `run_harness_trial.sh`, `harness_reading.py`, `decode_rate.py`, `stage.sh`; run records `runs/harness/`; logs `logs/dsv41-1214c-harness*.log`, `logs/dsv41-1214c-relay-local.jsonl`
- Maya workflow (Setup 12): `tmp/workflows/deepseek-maya-1216/register-max.md`, `acquire.md`, `load.md`, `measure.md`, `measure.json`, `prompt.md`, `context-1m.md`, `saturation.md`, `saturation.json`, `record.md`, `verify.md`, `teardown.md`, `state.json`; `tmp/workflows/deepseek-maya-1216/logs/setup.log`, `tmp/workflows/deepseek-maya-1216/logs/model-sha256.log`, `tmp/workflows/deepseek-maya-1216/logs/context-1m.json`; `tmp/workflows/deepseek-maya-1216/readings/*.csv` (`512.csv`, `128.csv`, `saturation-512.csv`), `tmp/workflows/deepseek-maya-1216/readings/saturation-512.*`, `tmp/workflows/deepseek-maya-1216/quality/*.csv` (`quality-maya-xs.csv`); script `tmp/workflows/deepseek-maya-1216/deepseek-maya.js`; source checkout and engine logs `logs/deepseek-maya-1216/src/project-maya/`; ledger E04-H13 to E04-H18
- High-context workflow (Setups 13 and 14, Maya default ladder, engine survey): `tmp/workflows/deepseek-1214-highctx/register.md`, `load.md`, `measure.md`, `measure.json`, `prompt.md`, `context-1m.md`, `saturation.md`, `saturation.json`, `maya-default-ladder.md`, `maya-default-ladder.json`, `engine-survey.md`, `engine-survey.json`, `teardown.md`, `record.md`, `verify.md`, `state.json`; scripts `highctx.js`, `records.js`, `run_ninfer.sh`, `probe.py`, `wait_ready.sh`, `run_context_1m.py`; readings `tmp/workflows/deepseek-1214-highctx/readings/512.csv`, `128.csv`, `saturation-512.csv`, `maya-default-saturation-512.csv`; quality `tmp/workflows/deepseek-1214-highctx/quality/quality-ninfer.csv`; logs `tmp/workflows/deepseek-1214-highctx/logs/` (`ninfer-a1.log`, `ninfer-m1.log`, `ninfer-m2.log`, `bench-512.log`, `bench-128.log`, `quality.log`, `context-1m.json`, `context-1m-run.log`, `saturation.log`, `maya-default-saturation.log`, `vllm-serve-test.log`, `llama-server-test.log`, `hf-dsv41-1214-metadata.json`); ledger E05-H19 to E05-H25
- Expert list: https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF/blob/54229d38d588a66d1c6cff08af7b281b9326c656/expert-selection/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.kept-experts.json
- Published flag levers of Setups 7 and 10: https://huggingface.co/yusufefeerg/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ1_M-DSpark-NInfer-v3 (`tuning.json`, copy in `tmp/workflows/deepseek-1214-faster/scout/yusuf/`)
- 1017 controls: [DeepSeek V4.1 Flash-1017](deepseek-v41-flash-1017.md), Setups 15, 18, 19, 20 and 23; [Quality, 2026-12-06](../../../reports/research/deepseek-v41/27-quality-2026-12-06.md); [Agentic task, 2026-12-07](../../../reports/research/deepseek-v41/29-agentic-2026-12-07.md); `tmp/workflows/e31-h145/run-local.md`
- E31 bars carried over: [quantized inference experiments](../../experiments/quantized-inference-experiments.md), E31-H134 to E31-H145
