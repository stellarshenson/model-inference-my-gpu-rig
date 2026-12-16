---
name: deepseek-v41-flash-1214
description: "Use when choosing DeepSeek V4.1 Flash-1214 (DeepSeek V4.1, 1214, the 1214 release, 763B MoE) for one user at the fastest single stream above 100 tok/s, many users or multi-agent work, or a coding run under DeepSeek Harness: NInfer-all with the WaveCut 1214 IQ2_XXS build cut to the Coder expert list and the 1214 DSpark drafter, RTX PRO 6000 alone."
---

# DeepSeek V4.1 Flash-1214 on this rig

DeepSeek V4.1 Flash-1214 is DeepSeek's 1214 release of V4.1 Flash, published 2026-12-12 under the MIT license, with the 1017 architecture and configuration (763B total parameters, config.json identical to 1017). Measured here on 2026-12-15 with NInfer-all 2026-12-15.1 on the RTX PRO 6000 alone. One user reads 117.40 tok/s mean at 512 completion tokens on a local cut of the WaveCut IQ2_XXS NInfer-all build to the expert list of the 1017 Coder build (192 of 384 routed experts a layer, every expert on the card) with the embedded 1214 DSpark drafter at 5 drafts (Setup 6), 2.9 percent above the 1017 single-user winner, [DeepSeek V4.1 Flash-1017](deepseek-v41-flash-1017.md) Setup 20 (114.05). Many users read 28.93 tok/s per request at 8 requests and 278.9 tok/s mean aggregate at 32 on the same cut with 32 lanes and no drafter (Setup 8), against 1017 Setup 23's 28.80 and 291.9, so Setup 23 remains higher at 32 requests. The cut scores 57/60 on the fixed 60-item set, as the full build does (Setups 4 and 6). On the full build (all 384 routed experts a layer, experts in pinned host memory) one user reads 74.77 tok/s on a fresh server and 98.60 after a warm-up at 4 and 8 requests with 3 drafts (Setup 9), and the coding harness passes 8 of 8 runs (Setup 5); the cut build also passes 8 of 8, with a median Harbor wall of 881.5 s against the full build's 701.5 s (Setup 11). Every 1017 number was measured on NInfer 2026-12-03.2 and every 1214 number on NInfer-all 2026-12-15.1 (423 or more commits later), so no difference between them can be attributed to the model alone. Last changed: 2026-12-16.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Single user: one request at a time, single-stream mean at 512 completion tokens | NInfer-all 2026-12-15.1, the WaveCut 1214 IQ2_XXS build cut here to the 1017 Coder expert list (192 of 384 routed experts a layer), every expert on the card, 1214 DSpark drafter at 5 drafts, RTX PRO 6000 alone | 117.40 tok/s mean at 512 tokens, 117% of the target; 120.00 maximum, 100.58 mean at 128 tokens (decode-only 118.07), 112.01 at 256; 57/60 on the fixed 60-item set | 100 tok/s; E02-H6 bar 108.35 with 54/60 or more, refuted below 100.0 | [Setup 6](#setup-6---ninfer-all-2026-12-151--1214-dspark-drafter-one-card-cut-build) |
| Multi-agent and multi-user: per-request speed that stays high as requests are added | NInfer-all 2026-12-15.1, the same cut build, no drafter, 32 lanes, every expert on the card, RTX PRO 6000 alone | 45.95 / 28.93 tok/s per request at 4 / 8 requests; 0.123 s mean first-token wait at 8; 278.9 tok/s mean and 290.9 maximum aggregate at 32; 189 of 189 sweep requests served | per-request speed holds as requests are added; E02-H8 bars 27.36 at 8 and 277.3 at 32 | [Setup 8](#setup-8---ninfer-all-2026-12-151-one-card-cut-build-many-users) |
| Multi-agent - coding harness: one agent task under the DeepSeek Harness 0.1.5-rc.1 goal-round scaffold | NInfer-all 2026-12-15.1, the full build, 1214 DSpark at 5 drafts, 262,144-token context, one lane, experts in pinned host memory, RTX PRO 6000 alone | 8 of 8 runs of jupyterlab-hello-anim passed, each with reward 1 and 6 of 6 verifier checks; median 701.5 s Harbor wall per run; one task, harder tasks unmeasured; the cut build of Setup 6 also passes 8 of 8 with a median of 881.5 s (Setup 11) | 8 of 8 (E01-H5) | [Setup 5](#setup-5---ninfer-all-2026-12-151--1214-dspark-drafter-coding-harness-one-card) |

Against the 1017 winners on this rig (1017 on NInfer 2026-12-03.2, 1214 on NInfer-all 2026-12-15.1):

| Workload | 1017 | 1214 | Difference |
|---|---|---|---|
| Single user, 512-token mean | 114.05 tok/s (1017 Setup 20: pruned Coder build, every expert on the card) | 117.40 (Setup 6: the full build cut to the same expert list, every expert on the card) | +2.9% |
| Single user, full build in host memory | 76.73 tok/s (1017 Setup 18: converted ISTA 2.00, 3 drafts) | 74.77 on a fresh server, 98.60 after a warm-up at 4 and 8 requests (Setup 9, 3 drafts) | -2.6% fresh, +28.5% warm |
| Many users, per request at 8 requests | 28.80 tok/s (1017 Setup 23, 32 lanes) | 28.93 (Setup 8, 32 lanes) | +0.5% |
| Many users, mean aggregate at 32 requests | 291.9 tok/s, 299.4 maximum, 189 sweep requests served (1017 Setup 23) | 278.9, 290.9 maximum, 189 sweep requests served (Setup 8) | -4.5% |
| Fixed 60-item set | 60/60 (1017 Setup 20 and Setup 18 builds, report 27) | 57/60 on the full build, 60/60 by value (Setup 4); 57/60 on the cut build, 59/60 by value (Setup 6) | -5.0 points |
| Coding harness, jupyterlab-hello-anim | 8 of 8, median 386 s (1017 Setup 15: IQ1_M 1.75 build, 3 drafts) | 8 of 8, median 701.5 s (Setup 5); on the cut build 8 of 8, median 881.5 s (Setup 11) | same pass rate; Harbor wall +81.7% (Setup 5), +128.4% (Setup 11) |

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
- **Published quality** - Atomic Chat measured its GGUF with llama.cpp against the release (native MXFP4 experts, BF16 dense weights): perplexity 2.854 against 2.515 and 85.2% top-1 agreement on neutral text, 2.093 against 1.896 and 90.3% on code, 12 windows of 4,096 tokens (build model card lines 78-81); publisher's figures, not measured here

Install the engine:

```sh
V=vendor/ninfer-all-2026-12-15.1; mkdir -p $V/dl $V/unpacked
cd $V/dl && curl -fL -C - -O https://github.com/iamwavecut/ninfer-all/releases/download/2026-12-15.1/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f65701483eda.tar.zst.001 \
  && curl -fL -O https://github.com/iamwavecut/ninfer-all/releases/download/2026-12-15.1/SHA256SUMS-ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f65701483eda.txt \
  && sha256sum -c --ignore-missing SHA256SUMS-ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f65701483eda.txt
zstd -dc ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f65701483eda.tar.zst.001 | tar -x -C ../unpacked
```

## Setup 1 - NInfer-all 2026-12-15.1 + 1214 DSpark drafter, full IQ2_XXS build, one card

Status: not recommended - 61.00 tok/s mean at 512 tokens, 61 percent of the 100 tok/s target; the same build at 3 drafts (Setup 9) reads 74.77 on a fresh server and 98.60 after a warm-up, and the single-user winner is the cut build (Setup 6, 117.40); below 1017 Setup 20 (114.05) and 1017 Setup 18 (76.73), both on NInfer 2026-12-03.2. E01-H1 Refuted.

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

Status: not recommended - device residency over two cards is refused, the tensor-parallel layout with CUDA graphs completes 0 requests, and without graphs it decodes 34.52 tok/s, 43.4 percent below Setup 1. E01-H2 Refuted.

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

Status: recorded - the many-user reading of the full build on the 8-lane fallback, 24.91 tok/s per request at 8 requests and 201.0 tok/s mean aggregate at 32 over 72 served; the 32-lane launch is refused, so E01-H3 is Blocked and the 8-lane readings are not scored; replaced as the many-user winner by the cut build at 32 lanes (Setup 8, 28.93 / 278.9); below 1017 Setup 23 (28.80 / 291.9 over 189 served, NInfer 2026-12-03.2).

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

Status: winner for the coding harness among the 1214 setups - 8 of 8 runs of jupyterlab-hello-anim passed, the same pass rate as 1017 Setup 15; median Harbor wall 701.5 s against 1017's 386 s, with the engine, build, drafter depth and rebuilt task image differing. E01-H5 Confirmed.

### Serve

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $NI $M1214 --ngram-table $TBL1214 --model-id deepseek-flash \
  --max-context 262144 --max-concurrency 1 --expert-residency host --expert-host-mib 131072 --spec dspark --draft-experts 0 \
  --cuda-graph --kv-capacity 262144 --kv-dtype bf16 --default-reasoning-effort high --host 127.0.0.1 --port 8080
```

Kit, rebuilt 2026-12-15 by `tmp/workflows/deepseek-1214/kit.sh` (`logs/dsv41-1214-harness-kit.log`): harbor 0.3.0 with daytona 0.240.0 and litellm 1.82.6 in `tmp/agent-bench/.venv-mh`; DeepSeek Harness `@deepseek-ai/dsh` 0.1.5-rc.1 offline tarballs, stock and goal-round patched by `src/scripts/dsh_headless_goal_patch.py`; task image `hb__gpu-benchmark-jupyterlab-hello-anim` (node v22.24.0, JupyterLab 4.7.0 from the unpinned `jupyterlab>=4.4,<5`); internal network `hb-e31-offline`; offline oracle reward 1 with 6/6 checks in 74 s. Relay and forwarder:

```sh
RELAY_TOKEN=$(cat tmp/workflows/e31-h145/relay.token) python3 -u src/scripts/openai_relay.py --listen 10.230.6.3:8092 \
  --upstream http://127.0.0.1:8080 --token-env RELAY_TOKEN --log logs/dsv41-1214-relay-local.jsonl
```

The forwarder container `hb-e31-forwarder` on `hb-e31-offline` passes ports 8091 and 8092 to 10.230.6.3 (`tmp/workflows/deepseek-1214/harness.sh`). One run (the campaign ran `tmp/workflows/deepseek-1214/run_harness_trial.sh <i>`, which writes under its record folder):

```sh
RELAY_TOKEN=$(cat tmp/workflows/e31-h145/relay.token) HARBOR_DOCKER_NETWORK=hb-e31-offline \
tmp/agent-bench/.venv-mh/bin/python src/scripts/qbench_agent.py --agent dsh --url http://127.0.0.1:8080 \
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

Status: winner for single user - 117.40 tok/s mean at 512 tokens, 117 percent of the 100 tok/s target, with 57/60 on the fixed 60-item set; 2.9 percent above 1017 Setup 20 (114.05), so it clears the 114.05 line at which E02-H6 replaces the 1017 single-user winner; Setup 20 ran on NInfer 2026-12-03.2, so the difference cannot be attributed to the model alone. The build is expert-pruned like the 1017 Coder build. E02-H6 Confirmed.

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

Measured 2026-12-15 (arm O5, 21:56:09-21:58:42Z, after a GPU wait from 20:30:56Z while the coding harness of Setup 5 held index 1); E02-H6; checkpoint `tmp/workflows/deepseek-1214-faster/arms.json`; CSVs `tmp/workflows/deepseek-1214-faster/runs/O5/O5-l1-128.csv`, `O5-l1-512.csv`, `O5-256.csv`; quality `runs/quality/dsv41-1214f-O5-quality.csv` with `.md` and `.raw.jsonl`; server log `logs/dsv41-1214f-O5.log`.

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

Status: not recommended - 107.22 tok/s mean at 512 tokens, 8.7 percent below Setup 6 (117.40); at 512 tokens the drafter proposed 39.6 percent more drafts and 4.8 percent more were accepted, so each round verified more rejected positions. E02-H7 Refuted.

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

Status: winner for many users - 28.93 tok/s per request at 8 requests and 278.9 tok/s mean aggregate at 32 (290.9 maximum), 189 of 189 sweep requests served; 16.1 and 38.8 percent above the full build's 8-lane Setup 3; against 1017 Setup 23 (28.80 / 291.9, NInfer 2026-12-03.2) +0.5 percent at 8 and -4.5 percent at 32, so 1017 Setup 23 remains higher at 32 requests. E02-H8 Confirmed.

### Serve

The Setup 6 line with `--max-concurrency 32` and without `--spec dspark`, as 1017 Setup 23:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $NI $M1214C --ngram-table $TBL1214 --model-id deepseek-v4.1-flash-1214-onecard \
  --max-context 32768 --max-concurrency 32 --expert-residency device --host 127.0.0.1 --port 8080
```

Benchmark, as Setup 3 with `$BC` of Setup 6: probes; `$BC --levels 1` with 128 tokens (timeout 1200 s) and 512 tokens (2400 s); the screen `$BC --levels 4,8 --max-tokens 512 --timeout 2400`; the sweep `$BC --levels 1,2,4,8,16,32 --max-tokens 512 --timeout 2400`.

### Measured

Measured 2026-12-15 (arm O32, 22:00:09-22:09:24Z); E02-H8; CSVs `tmp/workflows/deepseek-1214-faster/runs/O32/O32-l1-128.csv`, `O32-l1-512.csv`, `O32-l48.csv`, `O32-sat512.csv`; server log `logs/dsv41-1214f-O32.log`.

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
- Without `--spec` one request decodes 86.81 tok/s, not Setup 6's 117.40; a single user is served by Setup 6

## Setup 9 - NInfer-all 2026-12-15.1 + 1214 DSpark drafter at 3 drafts, full IQ2_XXS build, one card

Status: recorded - the fastest setup of the full 384-expert build on one card: 74.77 tok/s mean at 512 tokens on a fresh server (E02-H9 Confirmed, +22.6 percent over Setup 1's 5 drafts) and 98.60 after a warm-up of 4 and 8 concurrent requests (E02-H10 Confirmed, +31.9 percent over the fresh reading); the warm reading is 16.0 percent below the cut build (Setup 6, 117.40).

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
- Host: no jev_block_scorer process; load average 12.24 at the gate pass, 27.16 after the fresh 256-token run and 43.16 before the warm runs, most of it the server (789 and 2,243 percent CPU); the main workflow verifier's `sha256sum -c` over the two 1214 files ran beside the load until 22:10:16Z (99.9 percent CPU in the start-F1 process list) and ended before the first timed run (22:10:55Z); an outside DeLaval graph-engine python process (`A4_base.py`) is in the process lists from the warm 256-token run (140 percent CPU) to the end (117 percent)

### Traps

- The expert cache grows with use (VRAM 38,578 to 65,064 MiB during the warm-up), so a long-running server reads about 32 percent faster than a fresh one; compare readings at the same point of the server life and state the warm-up
- Setup 1's 5-draft line was measured only on a fresh server, so the gain of 3 drafts over 5 is measured for a fresh server only

## Setup 10 - NInfer-all 2026-12-15.1 + 1214 DSpark drafter at 3 drafts, GPU copies only, full IQ2_XXS build, one card

Status: not recommended - with `--expert-dma-share 1` the warm 512-token mean is 100.05 tok/s, 1.5 percent above Setup 9 warm (98.60) and inside the null band, and the fresh mean is 66.22, 11.4 percent below Setup 9 fresh (74.77). E02-H11 Refuted (null).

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
- Host: no jev_block_scorer process; load average 25.42 at the gate pass, 20.73 before the fresh 512-token run and 10.98 before the warm 512-token run; an outside DeLaval graph-engine python process (`A4_base.py`) is in every F1d process list at 102 to 112 percent CPU, beside every phase; at the start of Setup 9's warm 512-token run, the control of the warm comparison, it is not in the process list

### Traps

- The warm gain (+1.5 percent) is inside the spread of the warm rounds (95.64 to 102.60); the fresh loss (-11.4 percent) is outside the spread of both fresh arms (66.03 to 66.52 against 72.03 to 76.40)

## Setup 11 - NInfer-all 2026-12-15.1 + 1214 DSpark drafter, coding harness, one card, cut build

Status: recorded - 8 of 8 runs of jupyterlab-hello-anim passed on the cut build of Setup 6, the same pass rate as the full build (Setup 5), so the cut keeps the pass rate on this task; median Harbor wall 881.5 s, 25.7 percent above Setup 5's 701.5 s, so Setup 5 stays the coding-harness winner. E03-H12 Confirmed.

### Serve

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $NI $M1214C --ngram-table $TBL1214 --model-id deepseek-flash \
  --max-context 262144 --max-concurrency 1 --expert-residency device --spec dspark --draft-experts 0 \
  --cuda-graph --kv-capacity 262144 --kv-dtype bf16 --default-reasoning-effort high --host 127.0.0.1 --port 8080
```

The Setup 5 line with the cut build (`$M1214C`, Setup 6) and `--expert-residency device` in place of `--expert-residency host --expert-host-mib 131072`; every flag accepted. Kit, relay and forwarder as Setup 5, driven by `tmp/workflows/deepseek-1214-close/harness.sh` (log `logs/dsv41-1214c-harness.log`). One run (the campaign ran `tmp/workflows/deepseek-1214-close/run_harness_trial.sh <i>`, which writes under its record folder):

```sh
RELAY_TOKEN=$(cat tmp/workflows/e31-h145/relay.token) HARBOR_DOCKER_NETWORK=hb-e31-offline \
tmp/agent-bench/.venv-mh/bin/python src/scripts/qbench_agent.py --agent dsh --url http://127.0.0.1:8080 \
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

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| Two cards, `--devices 0,1 --tensor-parallel`, host experts, CUDA graphs off (b-tp-nograph) | 34.52 tok/s at 512 tokens against Setup 1's 61.00, -43.4 percent | E01-H2 | Refuted |
| 1214 DSpark drafter for many users (Setup 1's sweep against Setup 3's) | 20.59 against 24.91 tok/s per request at 8 (-17.3 percent), 199.0 against 201.0 mean aggregate at 32 | E01-H1 and E01-H3 readings | - |
| `--draft-confidence 0.35` on the Setup 6 line (Setup 7) | 107.22 against 117.40 tok/s at 512 tokens, -8.7 percent | E02-H7 | Refuted |
| `--expert-dma-share 1` on the Setup 9 line (Setup 10) | warm 100.05 against 98.60 tok/s, +1.5 percent; fresh 66.22 against 74.77, -11.4 percent | E02-H11 | Refuted (null) |
| Cut build with every expert on the card for the coding harness (Setup 11) | 8 of 8 passed, as Setup 5; median Harbor wall 881.5 s against Setup 5's 701.5 s, +25.7 percent | E03-H12 | Confirmed |

## Under test

None. E02-H6 to E02-H11, registered for the workflow `tmp/workflows/deepseek-1214-faster/` in [the 1214 experiments document](../../experiments/deepseek-v41-flash-1214-experiments.md), have verdicts (2026-12-15); E03-H12, registered for the workflow `tmp/workflows/deepseek-1214-close/`, has its verdict (2026-12-16).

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

## Sources

- Ledger: [DeepSeek V4.1 Flash-1214 experiments](../../experiments/deepseek-v41-flash-1214-experiments.md), E01-H1 to E01-H5 and E02-H6 to E02-H11 (verdicts 2026-12-15), E03-H12 (verdict 2026-12-16)
- Campaign plan and stage checkpoints: `tmp/workflows/deepseek-1214/plan.json`, `acquire.json`, `single.json`, `multi.json`, `quality.json`, `records.json`; workflow script `tmp/workflows/deepseek-1214/deepseek-1214.js`
- Run records: `tmp/workflows/deepseek-1214/runs/a/`, `runs/b/`, `runs/multi/`, `runs/quality/`, `runs/harness/`; engine records `runs/engine-*.txt`
- Server and client logs: `logs/dsv41-1214-*.log`
- Downloads and NAS: `tmp/workflows/deepseek-1214/download-result.json`, `nas-archive.json`, `nas-reverify.json`, `WaveCut--DeepSeek-V4.1-Flash-1214-*-nas-verify.txt`
- Build model cards: `models/dsv41-1214/README.md`, `models/dsv41-1214/engram/README.md`
- Faster-recipe workflow (Setups 6 to 10): `tmp/workflows/deepseek-1214-faster/scout.json` (published 1214 builds and recipes with their URLs, expert list proof), `build.json`, `cut-result.json`, `arms.json`, `records.json`, `nas-archive.json`; workflow script `deepseek-1214-faster.js`; run records `runs/O5/`, `runs/O5c/`, `runs/O32/`, `runs/F1/`, `runs/F1d/`, `runs/quality/`; logs `logs/dsv41-1214f-*.log`
- Close workflow (Setup 11): `tmp/workflows/deepseek-1214-close/harness.json`, `harness.md`, scripts `harness.sh`, `run_harness_trial.sh`, `harness_reading.py`, `decode_rate.py`, `stage.sh`; run records `runs/harness/`; logs `logs/dsv41-1214c-harness*.log`, `logs/dsv41-1214c-relay-local.jsonl`
- Expert list: https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF/blob/54229d38d588a66d1c6cff08af7b281b9326c656/expert-selection/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.kept-experts.json
- Published flag levers of Setups 7 and 10: https://huggingface.co/yusufefeerg/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ1_M-DSpark-NInfer-v3 (`tuning.json`, copy in `tmp/workflows/deepseek-1214-faster/scout/yusuf/`)
- 1017 controls: [DeepSeek V4.1 Flash-1017](deepseek-v41-flash-1017.md), Setups 15, 18, 19, 20 and 23; [Quality, 2026-12-06](../../../reports/research/deepseek-v41/27-quality-2026-12-06.md); [Agentic task, 2026-12-07](../../../reports/research/deepseek-v41/29-agentic-2026-12-07.md); `tmp/workflows/e31-h145/run-local.md`
- E31 bars carried over: [quantized inference experiments](../../experiments/quantized-inference-experiments.md), E31-H134 to E31-H145
