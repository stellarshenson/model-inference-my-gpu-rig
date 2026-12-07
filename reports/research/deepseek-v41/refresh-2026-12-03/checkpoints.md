# Quantized checkpoints of DeepSeek-V4.1-Flash-1017 that fit this rig - refreshed 2026-12-03

Scope: every published quantization of DeepSeek-V4.1-Flash at 3 bits or above that the Hugging Face API returned on 2026-12-03. The API search `DeepSeek-V4.1-Flash` returned 918 repos; eight queries together returned 939 unique repos; 453 names carry a quant keyword. Abliterated, uncensored and finetuned derivatives are out of scope (they are quantizations of a different model); mirrors and duplicate re-uploads are named in one line. No 2-bit checkpoint is considered. Sizes are from the HF API `?blobs=true` file metadata: GB = 10^9 bytes, GiB = 2^30 bytes. Labels: **measured** (run by the named party on the stated hardware, with enough method to reproduce), **claimed** (stated by a publisher, not independently reproduced), **estimate** (my arithmetic, shown).

## Verdict

- **Supported on this rig: yes for the checkpoint, unproven for the exact build.** The check: `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` UD-Q4_K_XL is 459.2 GB (427.7 GiB) with the Q6_K Engram table, or 500.7 GB (466.3 GiB) with its native MXFP8 table, against 503.2 GiB host RAM and a 96 GB RTX PRO 6000. Its 40 expert layers are all MXFP4, 288.78 GB measured from the split headers, no 2-bit tensor was found in the scanned shards, and the dense tensors are Q8_0 or higher; the smaller UD-IQ3_XXS, UD-IQ3_S and UD-Q3_K_XL fit too but contain 8.71-41.26 GB of 2-bit IQ2_S/IQ2_XS/IQ2_XXS tensors, so they fail a literal no-2-bit reading and are not shortlisted. Upstream llama.cpp carries the `deepseek41` architecture since PR #31086 (merged 2026-10-25, in release b11870). A 1-bit Unsloth GGUF has run on exactly this card model at 37.20 tok/s (`-ncmoe 9`, 95.2 GB VRAM, shi3z 2026-10-31); no 3-bit or 4-bit V4.1 run with correct output on sm_120 was found.
- **Install or run path** - llama.cpp built from main at or after b12233 (2026-11-09, external PLE loading, PR #31185). Mainline has no correct MXFP8 Engram support (PR #33316 is open, not merged), so the path below replaces the table with Q6_K:
  ```bash
  git clone https://github.com/ggml-org/llama.cpp ~/src/llama.cpp
  cd ~/src/llama.cpp
  cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_CURL=ON
  cmake --build build -j

  hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF --revision dfcee0ec8d6b874c6663eca0fc55d90ab32534c8 \
    --include "UD-Q4_K_XL/*" --exclude "UD-Q4_K_XL/*-00008-of-00009.gguf" \
    --local-dir ~/models/dsv41
  hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF --revision dfcee0ec8d6b874c6663eca0fc55d90ab32534c8 \
    --include "engram/*Q6_K*" --local-dir ~/models/dsv41

  ~/src/llama.cpp/build/bin/llama-server \
    -m ~/models/dsv41/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf \
    --ple ~/models/dsv41/engram/DeepSeek-V4.1-Flash-1017-engram-Q6_K.gguf_file \
    -ngl 99 -fit off -fa on --n-cpu-moe 30 --no-op-offload \
    -c 65536 -b 2048 -ub 512 -np 4 --jinja --host 127.0.0.1 --port 8080
  ```
  `--n-cpu-moe 30` keeps the first 30 layers' experts in host RAM; the last 10 layers' experts (72.19 GB) stay in VRAM. `--no-op-offload` is required on sm_120 with CPU experts, or output is garbage (issue #32367). `--moe-cache-mib N` can use spare VRAM as a hot-expert cache; unmeasured for this model. The lower-RAM variant swaps Q6_K for the IQ4_NL table (408.5 GB / 380.4 GiB). The unquantized alternative is the official 1017 checkpoint on FreeToken `main` (475.3 GiB, previous estimate 18.9 tok/s central).
- **Single-user decode on sm_120: estimate 14.4 tok/s central (10.4-23.4) for UD-Q4_K_XL + Q6_K Engram at `--n-cpu-moe 30`, and 13.0 (9.4-20.8) for UD-Q8_K_XL + Q6_K at `--n-cpu-moe 30`.** Arithmetic in Facts. Measured anchors on this card class, both 1-bit: 37.20 tok/s for UD-IQ1_S at `-ncmoe 9` (95.2 GB VRAM, Ryzen 9 9950X, 123 GiB RAM), and 76.0 tok/s for UD-IQ1_S + DSpark on a GCE RTX PRO 6000 with 180 GiB RAM at `--n-cpu-moe 12`. No 3-bit or 4-bit V4.1 measurement with correct output on sm_120 exists. Prefill with `--no-op-offload` is CPU-bound: about 88 tok/s on a 2.6k-token prompt in issue #32367.
- **Concurrency: yes.** `llama-server` batches concurrent requests across `-np/--parallel N` slots (continuous batching); the total `-c` is divided among the slots, so `-c 65536 -np 4` gives 16k per slot. The NVFP4 alternatives batch in vLLM (`--max-num-seqs 128` in NVIDIA's command) or SGLang (`--max-running-requests`), but neither stock engine runs on sm_120 for V4.1 yet (below).

## Changes since 2026-10-16

- **The official checkpoint was superseded by a retrained 1017 release on 2026-10-17.** `deepseek-ai/DeepSeek-V4.1-Flash-1017` was created 2026-10-17T02:40Z; weights at revision `1bae0e1088993b9b82de08f59de5be5a34e42170` (2026-10-17T05:46Z); current main `08c8657f02291e11b6f6b63e0e16014f8e748518` (2026-11-10) only adds `chat_template.jinja`. Same size as the 09-10 release (510.31 GB, 475.26 GiB, 48 shards) but every shard, the Engram tables and the DSpark drafter were retrained; all 48 files differ (claimed by PixelML and Nateemerson, who rebuilt packs from both).
- **The 1017 model card reports large benchmark gains over V4.1-Flash** (claimed): HLE 42.6 vs 36.8, Terminal-Bench 4.0 42.3 vs 31.2, DeepSWE v1.1 77.0 vs 74.2, ProgramBench 29.1 vs 20.3, NL2Repo-Bench 68.2 vs 65.4, Automation-Bench 60.5 vs 54.8, Agents' Last Exam 35.4 vs 31.8, Apex Bench v1.1 72.1 vs 64.6. Artificial Analysis' v5 index puts the hosted 1017 at about 32-33 (max effort), HLE 43.3, AA-LCR 82.7, SciCode 55.9, Terminal-Bench 4.0 28.8, MMMU-Pro 79.7 (claimed, third-party mirror of the AA leaderboard; no per-quant AA data).
- **The quant ecosystem was rebuilt on 1017 within days:** Unsloth GGUFs (2026-10-17, files revised 2026-10-29, Dynamic V3.1 preview announced 2026-11-02), LibertAIDAI NVFP4 (10-17), PixelML EXL3 (10-17), easthambuilds/bertholomus EXL3 (10-17 to 10-22), NVIDIA NVFP4 (10-30), diffbot's EXL3 pack re-based from V4.1-Flash to 1017 (commits to 2026-11-23).
- **llama.cpp merged first-class V4.1 support in PR #31086 on 2026-10-25 (release b11870),** then external Engram loading `--ple/--shard` (PR #31185, merged 2026-11-09) and new MoE flags `--moe-cache-mib`/`--moe-cache-cpu-share`. MXFP8 Engram support is still missing: mainline removed MXFP8, Unsloth's PR #30817 was closed unmerged, the live Unsloth fork is `unslothai/llama.cpp` PR #332 (`dsv41-mxfp8-pin`, open, tested on sm_100/B200), and PR #33316 ("Support mxfp8 pass-through") is open with its last commit on 2026-11-29. `ggml-org/DeepSeek-V4.1-Flash-1017-GGUF` (2026-11-07) publishes only Q2_K and Q2_K_S, both 2-bit and therefore excluded.
- **NVFP4 became the vendor-blessed 1017 format.** NVIDIA's 1017 NVFP4 (429.01 GB, 399.55 GiB) converts the routed experts MXFP4 to NVFP4 bit-exactly and the Engram tables FP8 to MXFP4 lossily (97.28 GiB). vLLM PR #61530 (MXFP4 Engram) and SGLang PR #47935 are merged. Stock vLLM and SGLang still fail on sm_120 for V4.1: vLLM issues #56837 (no FlashInfer SM120 sparse-MLA kernel for topk 1152) and #56892 (CUDA graphs unusable on SM120) are open on 2026-12-03, and SGLang issue #31578 (SM120 sparse prefill) is open.
- **The most downloaded quant family, ISTA-DASLab GSQ-RCO (2.70M downloads), is a 1.75-2.25 bpw family and is excluded by the 3-bit floor.** Its IQ2_XXS build claims 100% recovery on AIME25/GPQA-D/LCB v6 at 2.00 bpw; Unsloth disputes the recovery claims and publishes lower numbers for the same builds. Neither claim changes the exclusion.
- **DwarfStar added a 1017 pack and CUDA text support.** `antirez/deepseek-v4.1-flash-gguf` got a 1017 IQ2 build and a 1017 MXFP4-experts build on 2026-10-19; the ds4 guide now says V4.1 text runs on CUDA (DGX Spark Q2 SSD streaming, or resident shards across two Sparks), but pipeline execution is not implemented for V4.1 and the Q4 file remains the pre-1017 release.
- **New 3-bit non-GGUF formats appeared:** GRAFT 3.007 bpw (coolbho3k, 2026-10-19, reference decoder not yet published), dsx 3.0-bit (2026-10-25, custom Rust/CUDA engine, 25 tok/s on 2x RTX 3090; measured average 2.9956 bpw, marginally below the 3-bit floor), exlr8 k3 trellis (kindlingai, engine in progress).
- **No AWQ checkpoint exists and no standard GPTQ checkpoint exists.** `filter=awq` returns 0 for `DeepSeek-V4.1`; `filter=gptq` returns 18 repos that are MLX, dsx, Orinfer, AutoRound, abliterated or VQ builds, plus README mentions of "GPTQ-style" rounding. None is a GPTQ-format checkpoint loadable by GPTQModel or vLLM.
- **llama.cpp bug reports that matter on this rig:** UD-Q4_K_XL failed to load (`invalid ggml type 43`) and then produced nonsense on 8x RTX PRO 6000 (issue #31385, open, opened 2026-10-29); the MXFP8 Engram reading bug it hit is only addressed by open PR #33316 (not merged; last commit 2026-11-29), so the mainline failure stands. On sm_120 with CUDA op offload enabled, UD-IQ1_M emits garbage; `--no-op-offload` fixes it (issue #32367, open, 2026-11-16). Cached-prefix single-token corruption was reported in issue #30944 (open).

## Facts

### Which repository is 1017

| Repo | Created | Weights revision | Total | Files | Status |
|---|---|---|---|---|---|
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` | 2026-10-17 | `1bae0e1088993b9b82de08f59de5be5a34e42170` (2026-10-17T05:46Z) | 510.31 GB / 475.26 GiB | 48 shards + encoding/inference | the 1017 update; main 2026-11-10 adds only a chat template |
| `deepseek-ai/DeepSeek-V4.1-Flash` | 2026-09-10 | `314113f8a7dadb388215396ba5fbee2c610a04d6` (2026-10-16) | 510.31 GB / 475.27 GiB | 48 shards + tech report | the 09-10 release; any quant built before 2026-10-17 cannot contain 1017 |
| local archive `/mnt/nas-shared/models/deepseek-ai--DeepSeek-V4.1-Flash-1017` | copied 2026-10-25 | same 1017 files | 510,311,074,523 B measured | 56 entries | Engram shards 47+48 = 203,073,077,576 B (189.13 GiB on disk; 188.83 GiB tensor payload) |

- The 09-10 and 10-17 checkpoints are the same size and architecture but not interchangeable: all 48 shards, both Engram tables and the DSpark drafter changed (claimed by PixelML and Nateemerson, who assembled 1017 packs; Lucebox says "the 1017 update retrained the encoder with the language weights" and refuses a September vision encoder).
- Repository creation date alone does not settle provenance: `antirez/deepseek-v4.1-flash-gguf` was created 2026-09-11 and received 1017 files on 2026-10-19; `diffbot/...EXL3-3bpw-2x-RTX-PRO-6000` was created 2026-09-11 and its main line is now the 1017 pack. Use the commit history and `base_model` tag. The 1017 config retains `engram_layer_ids [1, 14]`, `engram_n_heads 8`, `engram_head_dim 256`, `engram_max_ngram_size 4`, `engram_num_embeddings [384006168, 384016682]`.

### 1017 checkpoints at 3 bits or above: NVFP4

| Repo | Revision | Total GB / GiB | Scheme | Created | Downloads | Engram | Reported quality |
|---|---|---:|---|---:|---:|---|---|
| `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` | `3ae9c0d3` | 429.01 / 399.55 | NVFP4 W4A4, group 16, routed experts bit-exact from MXFP4; attention/shared/vision/MTP at source precision | 2026-10-30 | 83,077 | MXFP4, 97.28 GiB, lossy | claimed: GPQA-D 92.93 vs 92.77 source; AA-LCR 80.19 vs 80.41; SciCode 57.32 vs 57.58; IFBench 76.47 vs 76.33; MMMU-Pro 78.73 vs 78.38; Terminal-Bench 2.1 81.11 vs 81.81 |
| `LibertAIDAI/DeepSeek-V4.1-Flash-1017-NVFP4` | `5be99cd1` | 429.01 / 399.55 | same layout, experts bit-exact MXFP4 to NVFP4, activation scales from NVIDIA's V4.1 calibration | 2026-10-17 | 701 | MXFP4, 97.28 GiB, cosine 0.9934 vs FP8 | none measured |
| re-uploads: `Miausis/...1017-NVFP4`, `nokkela-ai/...1017-NVFP4`, `OxBee/...NVFP4` | - | 429.0 / 399.5 each | copies of the NVIDIA/LibertAIDAI layout | 2026-10-31 to 11-21 | 44-62 each | as above | none |
| pre-1017 NVFP4: `nvidia/DeepSeek-V4.1-Flash-NVFP4` (2026-09-16, 10,027 dl), `LibertAIDAI/...NVFP4` (09-10, 111 dl), `msuiche`, `aidendle94`, `AxionML`, `TechnoBaptist`, `s-zaizen` | - | 386-491 GiB | pre-1017 weights, some with BF16 Engram | 2026-09-10 to 09-29 | 29-75 each | mixed | not 1017 |

- Both 1017 NVFP4 repos require a vLLM build with PR #61530 (merged) or SGLang at/after PR #47935 (merged 2026-11-03) to read the MXFP4 Engram. Neither stock engine has working SM120 sparse-MLA decode for V4.1 on 2026-12-03 (vLLM #56837 and #56892 open, SGLang #31578 open), so this format is not a one-card path on this rig yet.
- The expert conversion is lossless in weights but W4A4 activation scales make the inference not bit-identical; NVIDIA states "lossless weight conversion does not imply identical inference outputs".

### 1017 checkpoints at 3 bits or above: GGUF

| Repo / variant | Revision | Total GB / GiB | Experts | Created / revised | Downloads | Engram default | KLD wiki1100 / long17k; top-1 |
|---|---:|---:|---|---:|---:|---|---|
| `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` UD-Q4_K_XL | `dfcee0ec` | 500.70 / 466.31 (459.22 / 427.7 with Q6_K Engram) | MXFP4 288.78 GB experts + 9.17 GB dense (Q8_0 and lower-bit mix); 0 GB 2-bit in the scanned shards | 2026-10-17 / 2026-10-29 | 1,177,963 (repo) | MXFP8 202.76 GB; swap Q6_K 161.28 | 9.00e-3 / 4.46e-3; 98.2% / 98.5% |
| `unsloth` UD-Q8_K_XL | `dfcee0ec` | 508.37 / 473.46 (466.89 / 434.8 with Q6_K) | MXFP4 288.78 GB experts, BF16 dense about 16.9 GB; 0 GB 2-bit | as above | as above | MXFP8 202.76 GB | 4.76e-3 / 2.81e-3; 98.5% / 98.7% |
| `unsloth` UD-IQ3_XXS | `dfcee0ec` | 394.73 / 367.62 | 3-bit class but 41.26 GB of IQ2_S/IQ2_XS/IQ2_XXS (17.7%); excluded | as above | as above | Q6_K 161.28 GB | 0.0625 / 0.0430; 94.6% / 95.1% |
| `unsloth` UD-IQ3_S | `dfcee0ec` | 423.63 / 394.53 | 3-bit class but 14.51 GB IQ2_S (5.5%); excluded | as above | as above | Q6_K 161.28 GB | 0.0316 / 0.0195; 96.0% / 96.8% |
| `unsloth` UD-Q3_K_XL | `dfcee0ec` | 485.06 / 451.75 | 3-bit class but 8.71 GB IQ2_S (3.1%); excluded | as above | as above | MXFP8 202.76 GB | 0.0204 / 0.0114; 96.5% / 97.4% |
| `ggml-org/DeepSeek-V4.1-Flash-1017-GGUF` Q2_K / Q2_K_S | `6bc1f89d` | 334.81 / 311.82; 298.01 / 277.54 | 2-bit | 2026-11-07 | 8,252 | built-in | excluded: 2-bit |
| `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` IQ1_M / IQ2_XXS / IQ2_XS | `65d53bc8` | 231.32 / 215.4; 248.84 / 231.8; 265.83 / 247.5 | 1.75 / 2.00 / 2.25 bpw | 2026-10-23 | 2,696,248 | IQ4_NL 110.6 GB | excluded: below 3 bits; claimed AIME25 100.00, GPQA-D 90.91, LCB v6 89.71 for IQ2_XXS, disputed by Unsloth |
| `nathanmp/DeepSeek-V4.1-Flash-1017-IQ4_KS-GGUF` | `8706fb4f` | 417.82 / 389.13 (incl. Engram) | IQ4_KS experts, Q8_0 dense, Engram Q4_K | 2026-11-16 | 2,360 | Q4_K in main files | no KL; delphi.cpp fork, not mainline llama.cpp |
| `mxxm-t/DeepSeek-V4.1-Flash-1017-GGUF` MXFP4 | `3b1bd7ea` | 412.45 / 384.12 (incl. Engram) | MXFP4 experts | created 2026-09-11, MXFP4 set through 2026-11-26 | 2,879 | MXFP4, about 97 GiB | no KL; mx-llama.cpp fork, multi-GPU layer split |
| `magnitudedev/DeepSeek-V4.1-Flash-1017-GGUF` MXFP4_MOE; `kernelpool/...MXFP4` | `2efba025`; `b8cdd1a2` | 510.30 / 475.25; 511.21 / 476.10 | MXFP4 experts, rest official | 2026-11-06; 2026-10-22 | 6,814; 221 | FP8 kept | no size saving over official; no KL |
| `antirez/deepseek-v4.1-flash-gguf` 1017 MXFP4-experts | `9dcee516` | 501.60 / 467.15 | MXFP4 experts, 278 GiB main weights | 2026-10-19 | 387,755 (repo) | native FP8 188.83 GiB | DwarfStar format, no KL; CUDA path is Spark-oriented |
| pre-1017 `vcruz305/DeepSeek-V4.1-Flash-GGUF` Q3_K_M / Q4_K_M / Q8_0 | `c4a085541c` | 347.27 / 323.42; 444.74 / 414.19; 507.95 / 473.07 | 3.8 / 4.25 / 8+ bpw | 2026-09-10, not updated | 7,807 | Q3_K 78.8 GiB in Q3_K_M | no KL; built before llama.cpp merged support, loadability unverified |
| pre-1017 `Solstice-AI/DeepSeek-V4.1-Flash-GGUF` Q3_K_M / Q4_K_M / Q8_0 | `8bee5763` | same ladder | same files | 2026-09-12, last modified 2026-10-15 | 5,899 | same | mirror-like; pre-1017 only |
| pre-1017 `JigSawPT/DeepSeek-V4.1-Flash-GGUF` MXFP4 | `be6653ae` | 501.81 / 467.35 | MXFP4 | 2026-09-11 | 384 | MXFP4 Engram | fork-only, pre-1017 |

- Tensor types were read from the GGUF split headers on 2026-12-03 (first 7 MB of each shard, ggml type ids): UD-Q4_K_XL is 288.78 GB MXFP4 (type 39) plus 9.17 GB dense, with 0 GB of 2-bit types; UD-Q8_K_XL is MXFP4 experts plus BF16 dense; UD-Q3_K_XL carries 8.71 GB IQ2_S (type 22); UD-IQ3_S 14.51 GB IQ2_S; UD-IQ3_XXS 41.26 GB of IQ2_S/IQ2_XS/IQ2_XXS (17.7%). Under a literal no-2-bit-tensor rule only UD-Q4_K_XL and UD-Q8_K_XL qualify among the Unsloth files.
- Unsloth states that Q4 and Q8 retain the official MXFP4 experts, so their labels describe the non-expert tensors: Q4 stores many non-expert weights in Q8_0, Q8 uses BF16. Q4's KLD therefore measures dense and Engram handling, not expert quantization; Q8 is the closest export to the official weights that fits this host with the Q6_K table (434.8 GiB).
- The KLD values in the table use each row's default Engram table. A swap to Q6_K or IQ4_NL changes the result; Unsloth publishes some Engram-precision comparisons but not for every quant, so the swapped totals are memory choices with partly unmeasured quality.
- Unsloth's standalone Engram tables can replace the default shard in any Unsloth build: MXFP8 202.76 GB (lossless), Q6_K 161.28 GB, Q5_K 135.17 GB, IQ4_NL 110.60 GB. `--ple` (b12233+) loads one directly; without `--ple`, the table must be renamed into the quant's table slot with `engram/set_split.py`.
- Totals with the swappable tables: UD-Q4_K_XL 459.2 GB / 427.7 GiB (Q6_K) or 408.5 GB / 380.4 GiB (IQ4_NL); UD-Q8_K_XL 466.9 GB / 434.8 GiB (Q6_K) or 416.2 GB / 387.6 GiB (IQ4_NL).
- MXFP8 tables (the default for UD-Q3_K_XL, UD-Q4_K_XL, UD-Q8_K_XL) are read as F8_E4M3 and give wrong output on llama.cpp b12233 and later; open PR #33316 proposes pass-through but is not merged. Use the live Unsloth fork `unslothai/llama.cpp` PR #332 (`dsv41-mxfp8-pin`, open; tested on sm_100/B200) as #30817 was closed unmerged, or swap to Q6_K/Q5_K/IQ4_NL. UD-IQ3_XXS and UD-IQ3_S default to Q6_K and are unaffected.
- Unsloth's own benchmarks (claimed, 512K context for agentic, 128K for general, 35.1B tokens): UD-Q8_K_XL AIME25 97.08, GPQA-D 90.47, LCB v6 85.90, average 87.68; UD-IQ2_XXS AIME25 96.88, GPQA-D 88.95, LCB 83.62; UD-IQ1_M AIME25 95.00, GPQA-D 88.38, LCB 84.38. No AIME/LCB row is published for the IQ3/Q3/Q4 builds; the KLD table above is the evidence for them.
- `unsloth` documents 3-bit RAM/VRAM planning at 256-290 GB and 4-bit at 305 GB with the Engram table on SSD; my compliant Q4/Q8 totals are 380-435 GiB resident (408-467 GB on disk), consistent with the 4-bit figure plus the Engram share.

### 1017 checkpoints at 3 bits or above: EXL3

| Repo / variant | Revision | Total GB / GiB | Experts | Created | Downloads | Engram | Reported quality |
|---|---:|---:|---|---:|---:|---|---|
| `diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000` (now 1017) | `df0e545f` (2026-11-23) | 345.57 / 321.84 total; core pack 332 GB | EXL3 3-bit, 3.0 bpw calibrated (coolbho3k method) | 2026-09-11, re-based | 1,775 | int4 fp16s32, 111 GB / 103.29 GiB | claimed: KL neutral 0.0520, code 0.0309, agentic 0.0110, short100 0.0349; GSM8K-200 98.5%, HumanEval 97.0%; 105-110 tok/s on 2x RTX PRO 6000 |
| `PixelML/DeepSeek-V4.1-Flash-1017-EXL3-3bpw` | `3d095b72` | 223.01 / 207.69; + official Engram 203.07 / 189.13 | EXL3 K=3, MUL1, no calibration | 2026-10-17 | 73 | not included | none measured |
| `Nateemerson/DeepSeek-V4.1-Flash-1017-EXL3-3bpw-2x-RTX-PRO-6000` | `bdac962b` | 331.81 / 309.02 | repack of PixelML experts + int4 Engram + DSpark | 2026-10-18 | 226 | int4, 111 GB | GSM8K-200 98.5%, HumanEval 95.1%; 105 tok/s on 2x RTX PRO 6000 |
| `cliecy/DeepSeek-V4.1-Flash-1017-EXL3-3bpw-2xRTXPRO6000` | `4d8987a3` | 333.98 / 311.04 (incl. 24 GB runtime overlay) | repack, prebuilt sm_120 runtime | 2026-10-18 | 123 | int4 | 90-110 tok/s on 2x RTX PRO 6000, no Docker |
| `easthambuilds/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw` | `1a8bb600` | 253.33 / 235.94; + official Engram = 456.40 / 425.07 | 3.52 bpw, agentic calibration | 2026-10-20 | 119 | not included | claimed KL: Wikitext-2 0.0738, FineWeb-Edu 0.0415, Aya 0.0808, Toucan 0.3595, held-out agentic 0.0813; top-1 89.8-94.3% |
| `easthambuilds/...EXL3-3.75bpw` | `3c39fdf9` | 270.33 / 251.76; + Engram = 473.40 / 440.89 | 3.76 bpw | 2026-10-22 | 72 | not included | claimed KL: 0.0594 / 0.0347 / 0.0644 / 0.3452 / 0.0762; top-1 91.0-94.4% |
| `bertholomus/DeepSeek-V4.1-Flash-1017-EXL3-4.0bpw` | `f3657818` | 288.43 / 268.63; + Engram = 491.50 / 457.76 | 4.02 bpw, dense 6 bpw | 2026-10-19 | 300 | not included | KL not measured |
| `LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw` | `04a492fc` | 257.64 / 239.95; + Engram = 460.71 / 429.08 | 3.53 bpw, dense 6 bpw | 2026-10-17 | 723 | not included | claimed perplexity +0.8% code / +0.1% prose vs 1017 |
| `LakyFx/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw-TensorFold` | `56d03371` | 700.96 / 652.82 repo total (92 files, more than one pack) | 3.5 bpw, Pollard map | 2026-10-17 | 190 | not included | not stated |

- Every EXL3 1017 pack needs a fork or kit; upstream ExLlamaV3 has no DeepseekV41 model class yet (stated in LibertAIDAI's card). The working recipes are vLLM + `vllm-exl3` with diffbot's patches (TP2 on 2x 96 GB), or TensorFold TP3/TP4 on DGX Spark/GB10. No TP1 one-card plan was published for a 96 GB card with 503 GiB host RAM.
- Below the floor: EXL3 2.5, 2.7, 2.8, 2.875, 2.9 bpw packs (LibertAIDAI, Mia-AiLab, easthambuilds sibling, bertholomus, HeNryous, ChiTako, and others) are all below 3 bits and excluded. diffbot's withdrawn 2.0 bpw pack stays excluded.

### DwarfStar packs and other 3-bit formats

| Repo / format | Revision | Total GB / GiB | Scheme | Created | Downloads | Engram | Quality / runtime |
|---|---:|---:|---|---:|---:|---|---|
| `antirez/deepseek-v4.1-flash-gguf` `ds41f-mxfp4` | `9dcee516` | 501.60 / 467.15 (main weights 278 GiB) | MXFP4 routed experts, Q8 attention/shared/head, native FP8 Engram | 2026-10-19 | 387,755 | FP8 188.83 GiB included | DwarfStar ds4 CUDA path targets DGX Spark; one 96 GB discrete card not documented; pipeline not implemented for V4.1 |
| `antirez` `ds41f-q4` | same repo | 518.6 GB / 482.98 GiB (main 294.15 GiB) | Q4_K experts | 2026-09-12 | as above | FP8 188.83 GiB | pre-1017 weights; must not be used with 1017 |
| `nazeshinjite/DeepSeek-V4.1-Flash-1017-ds4-GGUF` | `197848f0` | 366.68 / 341.50 | Q2 (IQ2_XXS/Q2_K) | 2026-10-18 | 65,471 | FP8 | excluded: 2-bit |
| `coolbho3k/DeepSeek-V4.1-Flash-1017-GRAFT-3bpw` | `faf1e914` | 223.5 / 208.1 backbone; + official Engram = 426.6 / 397.2 | GRAFT-MX trellis, 3.0066 bpw experts | 2026-10-19 | 633 | not uploaded; copy official FP8 tensors | earlier release KL 0.0369 at 3.006 bpw; `inference: false`, reference decoder "to be published separately" |
| `icecubetr/DeepSeek-V4.1-Flash-1017-dsx-3.0bit` | `6d561b58` | 214.6 / 199.9 single GGUF; + official Engram read at runtime | dsx mixed PTQ1_0/Q2_0/Q3_K experts, 2.9956 bpw average (below the floor by 0.0044; listed for information, not shortlisted) | 2026-10-25 | 403 | official shards, not included | claimed KL 0.1284, top-1 85.39%, PPL 8.965; about 25 tok/s on 2x RTX 3090, 192 GB RAM; custom dsx engine |
| `kindlingai/deepseek-v4.1-flash-exlr8` k3 | `d65d3d71` | 425 GB weights incl. Engram; 222 GB resident with Engram on disk | exlr8 trellis 3-bit experts | 2026-10-31 | 68,827 | native FP8, range-read | engine `kindlingai/gr8` in progress; layout is TP-sliced |
| `intel-ai/DeepSeek-V4.1-Flash-1017-MXFP4-Mixed-CT-AutoRound` | `2d89d7e9` | 510.5 / 475.5 | MXFP4 experts, MXFP8 linears; Engram table FP8 retained | 2026-12-01 | 80 | FP8 shards 101.54 GB each, same as official | no size saving over official; vLLM recipe |
| `immiq/DeepSeek-V4.1-Flash-1017-Orinfer-A2-W4A8` | `c7f2bb99` | 545.9 / 508.4 | W4A8 SmoothQuant + Hessian-GPTQ, INT8 on L15/L39 | 2026-10-31, updated 2026-12-03 | 2,296 | host tables about 206 GiB | Ascend 910B only; excluded for this rig |
| `swisssafe/DeepSeek-V4.1-Flash-1017-NVFP4-Coder-192E` | `9c68d2fc` | 276.0 / 257.1 | NVFP4, 192 of 384 experts | 2026-11-22 | 383 | - | pruned model, not the full checkpoint |

### Below the 3-bit floor (excluded, listed for completeness)

| Family | Repo | Size | Scheme | Downloads | Quality |
|---|---|---|---:|---|---:|
| Unsloth UD-IQ3_XXS / UD-IQ3_S / UD-Q3_K_XL | `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` | 394.7-485.1 GB | 3-bit average, but 8.71-41.26 GB of IQ2_S/IQ2_XS/IQ2_XXS tensors | 1,177,963 | KLD 0.0204-0.0625; excluded under the literal no-2-bit-tensor reading |
| ISTA GSQ-RCO | `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` | 231-266 GB | 1.75-2.25 bpw | 2,696,248 | claimed AIME25 100 / GPQA 90.91 / LCB 89.71 at 2.00 bpw; disputed by Unsloth (AIME25 about 95.2, avg 83.68) |
| Maya | `peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF` | 278-339 GB + Engram | IQ1_S / IQ2_XXS+IQ3_XXS | 153,925 | top-1 92.6% (S), NLL +3.2%; 87.5%, +8.7% (XS) |
| Lucebox ROCMFP | `Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF` | 383-405 GB | 2.5-3.5-bit mix, AMD | 10,358 | KL 0.194-0.265, top-1 78.6-81.5% |
| Baekpica VQ / hVQ / iVQ | `Baekpica/DeepSeek-V4.1-Flash-1017-*-GGUF` | 317.6 GB | about 1.6 bpw experts | 850 / 608 / 276 | KL 0.350-0.369 |
| lecore VQ | `staccs/DeepSeek-V4.1-Flash-1017-lecore-vq10sh12-GGUF` | 99.1 GB + original Engram | 10-12-bit VQ per 8 dims, about 1.6 bpw | 13,173 | KL 0.797, PPL 3.615 |
| TRL-R2 | `flaviodelgrosso/deepseek-v4.1-flash-1017-gguf` | 349.3 GB | about 2 bpw, Apple Razor only | 6,943 | next-token agreement 96-98% on 48 prompts |
| DSX 2.6/2.8, EXL3 2.x, STQ 2.7, Q2_K | multiple | various | below 3 bits | - | - |

### Engram treatment, which sets host RAM and quality

| Family | Engram storage | Size | Effect |
|---|---|---:|---|
| Official 1017 | FP8 E4M3, UE8M0 scales | 188.83 GiB tensor payload; 189.13 GiB in shards 47+48 | lossless reference |
| `unsloth` GGUF | native per quant: IQ4_NL 103.00 GiB (IQ1), Q5_K 125.89 (IQ2/Q2), Q6_K 150.21 (IQ3), MXFP8 188.83 (Q3/Q4/Q8); all four tables sold separately | 103-188.83 GiB | swappable with `--ple`; Q6_K/Q5_K/IQ4_NL load on b12233+, MXFP8 needs the Unsloth fork PR #332 or the open PR #33316 |
| NVIDIA / LibertAIDAI NVFP4 | MXFP4 (E2M1 + E8M0) | 97.28 GiB | lossy; cosine 0.9934 vs FP8 source |
| diffbot EXL3 | int4 with fp16 scale per 32 | 103.29 GiB | lossy; KL includes it |
| ISTA GSQ-RCO | IQ4_NL, shared across builds | 103.00 GiB (110.60 GB), 4.50 bpw | excluded family |
| DwarfStar MXFP4 / Q4 | native FP8, included | 188.83 GiB | read row-by-row; never fully resident in ds4 |
| PixelML / easthambuilds / bertholomus / LibertAIDAI EXL3 | not included; serve official shards 47+48 | 188.83 GiB FP8 | adds 203 GB disk and RAM/page-cache |
| GRAFT 3bpw | unchanged FP8, copied from official; not uploaded (101 GB per table) | 188.83 GiB | - |
| dsx 3.0-bit | not included; official shards read at runtime | 188.83 GiB | - |
| nathanmp IQ4_KS | Engram Q4_K + Q8_0 WKV + BF16 Q/K inside the main files | part of 389.13 GiB | - |
| mxxm-t MXFP4 | MXFP4, about 97 GiB in two shards | 97 GiB | - |
| peasantsmith Maya | Q6_K, included in the download | 150.21 GiB | read from SSD |
| Intel AutoRound | FP8 table retained; small `engram.embed` tensors BF16 | 188.83 GiB | why the 1017 AutoRound is not smaller than official |

### Memory fit and decode arithmetic

Host RAM 503.2 GiB; PRO 6000 has 96 GB nominal (102.6 GB, 95.6 GiB), 92.4 GB usable at the 90% fill limit; I reserve 77.5 GB for expert weights after dense weights, KV and buffers.

| Variant | Total with Q6_K Engram | Alternative total | Fits 503.2 GiB |
|---|---:|---:|---|
| UD-Q4_K_XL | 459.2 GB / 427.7 GiB | 408.5 GB / 380.4 GiB (IQ4_NL); 500.7 / 466.3 (native MXFP8) | yes, 37-123 GiB spare |
| UD-Q8_K_XL | 466.9 GB / 434.8 GiB | 416.2 GB / 387.6 GiB (IQ4_NL); 508.4 / 473.5 (native MXFP8) | yes, 30-116 GiB spare |
| NVIDIA NVFP4 | 429.0 GB / 399.6 GiB (Engram included) | - | yes, 104 GiB spare |
| diffbot EXL3 3bpw | 345.6 GB / 321.8 GiB (Engram included) | - | yes, 181 GiB spare |
| easthambuilds EXL3 3.5bpw | 456.4 GB / 425.1 GiB (official FP8 Engram) | - | yes, 78 GiB spare |
| bertholomus EXL3 4.0bpw | 491.5 GB / 457.8 GiB (official Engram) | - | yes, 45 GiB spare |
| DwarfStar MXFP4 | 501.6 GB / 467.2 GiB (Engram included) | - | yes, 36 GiB spare |

UD-IQ3_XXS (320.5 GiB with the IQ4_NL table), UD-IQ3_S (347.3 GiB) and UD-Q3_K_XL (365.9 GiB) also fit but are excluded because they contain 2-bit tensors.

Shortlist, in fit order, all with no tensor below 3 bits and all within 503.2 GiB host RAM plus a 96 GB card:

1. `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`, UD-Q4_K_XL with `engram/DeepSeek-V4.1-Flash-1017-engram-Q6_K.gguf_file` - 459.2 GB (427.7 GiB), 14.4 tok/s estimate, llama.cpp merged path. Its experts are the official MXFP4; no 2-bit tensor was found in the scanned shards.
2. Same repo, UD-Q8_K_XL with the Q6_K table - 466.9 GB (434.8 GiB), 13.0 tok/s estimate; closest to the official weights, the same MXFP4 experts with BF16 dense.
3. `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` - 429.0 GB (399.6 GiB), per-benchmark fidelity near source (GPQA 92.93 vs 92.77); fits memory but not runnable on sm_120 with stock vLLM/SGLang on 2026-12-03.
4. `diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000` - 345.6 GB (321.8 GiB); measured at 105-110 tok/s on 2x RTX PRO 6000, but the published recipe is TP2 and no TP1 plan for one 96 GB card exists.
5. `easthambuilds/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw` plus the official Engram shards - 456.4 GB (425.1 GiB); the best measured 3.5-bit KL, but its kit is TensorFold TP3 on three DGX Sparks.
6. `bertholomus/DeepSeek-V4.1-Flash-1017-EXL3-4.0bpw` plus the official Engram shards - 491.5 GB (457.8 GiB); 4.02 bpw, no KL measured, leaves 45 GiB of host RAM spare.
7. `antirez/deepseek-v4.1-flash-gguf` `ds41f-mxfp4` (1017) - 501.6 GB (467.2 GiB); fits with 36 GiB spare, but the DwarfStar CUDA path targets DGX Sparks and one discrete 96 GB card is not documented.

The fit is not the only constraint: `unsloth` UD-IQ3_XXS (320.5 GiB with IQ4_NL, 19.3 tok/s estimate) and UD-IQ3_S/UD-Q3_K_XL fit more comfortably but contain 2-bit tensors, so they are excluded under the literal rule. If the Star Colonel accepts a checkpoint-average reading (3.1, 3.5 and 3.8 bits), UD-IQ3_XXS becomes the fastest option at about 19 tok/s.

Decode estimate method, same tiers as `03-fit-analysis.md`: dense bytes 9.73 GB per token for Q4 (9.03 GB per-layer measured plus 0.70 GB output head) and 16.0 GB for Q8 (BF16 dense); routed expert bytes `6 x 40 x expert size` per token, split between VRAM-resident layers (654/1,150 GB/s) and CPU layers (50/112 GB/s); O = 12/3 ms. UD-Q4_K_XL and UD-Q8_K_XL keep the official expert size of 18.80 MB because their experts are unchanged MXFP4. `L_gpu` is the number of whole expert layers that fit in 77.5 GB.

| Variant | Expert size | Routed GB/token | Layer GB | GPU layers | Low ms / tok/s | High ms / tok/s | Central |
|---|---:|---:|---:|---:|---|---|---:|
| UD-Q4_K_XL | 18.8 MB | 4.512 | 7.219 | 10 | 96.3 / 10.4 | 42.7 / 23.4 | 14.4 |
| UD-Q8_K_XL | 18.8 MB | 4.512 | 7.219 | 10 | 105.9 / 9.4 | 48.1 / 20.8 | 13.0 |

- Example arithmetic, UD-Q4_K_XL low set: `1000 x (9.73/654 + 10/40 x 4.512/654 + 30/40 x 4.512/50) + 12 = 96.3 ms`; high set: `1000 x (9.73/1150 + 10/40 x 4.512/1150 + 30/40 x 4.512/112) + 3 = 42.7 ms`; central `2000/(96.3+42.7) = 14.4 tok/s`. The script is `tmp/refresh-2026-12-03/est.py` with output `tmp/refresh-2026-12-03/logs-estimate.txt`.
- Engram row reads are not in the estimate: 48 rows of 4 KiB per token, about 192 KiB, from page cache once the 103-189 GiB table is warm. The table fits in the remaining RAM in every row above. Cold random reads from the Hyper-V virtual disk are the risk, unchanged from the 2026-10-16 finding.
- The estimate assumes the other project's process stays off the PRO 6000. With 25.7 GiB held, the 77.5 GB expert budget falls to about 50 GB, GPU layers drop from 10 to 6 and central decode falls by roughly 10% (estimate: 96.3/42.7 ms becomes 105/47 ms, central 14.4 becomes 13.2 tok/s).

### Quality summary across protocols

- Among the compliant GGUFs, UD-Q8_K_XL (0.00476) is closest to the official weights, then UD-Q4_K_XL (0.0090); the gap between them is 0.3 points of wiki1100 top-1 and 0.2 points of long17k top-1. The excluded IQ3/Q3 files have worse KLD (0.0204 to 0.0625), so compliance costs no quality here.
- Across families the numbers are not directly comparable: Unsloth uses wiki1100/long17k at 512K context, diffbot uses AtomicChat corpora with top-512 logprobs, easthambuilds uses exllamav3 `model_diff` on 100x2048 tokens, dsx uses Lucebox's 8x1024 set, and ISTA/NVIDIA use task benchmarks. A 3-bit EXL3 KL of 0.0738 (Wikitext-2) and a 3.1 bpw GGUF KL of 0.0625 (wiki1100) are different rulers.
- No published quant of 1017 at 3-4 bits is benchmarked on AIME or LiveCodeBench except Unsloth's UD-Q8_K_XL reference row (AIME25 97.08, LCB 85.90); the other 3-bit/4-bit options have KLD or perplexity only. The 1-bit/2-bit rows and the disputed ISTA 2-bit rows also carry task benchmarks.

## Open questions

1. Does UD-Q4_K_XL with the Q6_K Engram load and decode correctly on the RTX PRO 6000 under WSL2 with `-ngl 99 -fit off --n-cpu-moe 30 --no-op-offload`? Check: one 256-token prompt plus a GSM8K-8 sanity run; the only sm_120 run of this file used the broken MXFP8 table and produced gibberish (issue #31385), and no run without it is published.
2. Does PR #33316 (MXFP8 pass-through, open, last commit 2026-11-29) fix the native-table path, or does the Q6_K swap remain the only route? Check: build the PR, then the load plus the 2+2 and 1234*2 probes.
3. What is the real decode rate on this card? Check: `llama-bench` or a 128-token decode, after the correctness probes; my 13.0-14.4 tok/s is an estimate from bandwidth tiers, not a measurement.
4. Does the `--no-op-offload` prefill penalty (about 88 tok/s on 2.6k tokens in #32367) scale with expert layers? Check: 2k, 8k and 32k prompts with and without the flag.
5. Does `--moe-cache-mib N` raise decode by caching hot CPU experts in the 3 GB of spare VRAM? Unmeasured; the deepseek41 follow-up PRs are still open.
6. Will FreeToken `main` accept an NVFP4 1017 layout (NVIDIA or LibertAIDAI), or only the official checkpoint? Check: its expert-format loader at `main` against `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4`.
7. Do vLLM #56837/#56892 and SGLang #31578 close? If they do, the NVFP4 1017 (399.6 GiB, near-source quality) becomes the best one-card path; until then it is not runnable on sm_120.
8. Which Engram table is the right RAM/quality trade for UD-Q4_K_XL: Q6_K (161.28 GB; 427.7 GiB total model) or IQ4_NL (110.60 GB; 380.4 GiB total)? No KLD is published for the IQ4_NL Engram against the 1017 FP8 tables.
9. Does the Star Colonel read the 3-bit floor per checkpoint or per tensor? A per-tensor reading excludes UD-IQ3_XXS (41.26 GB of IQ2 tensors), UD-IQ3_S (14.51 GB) and UD-Q3_K_XL (8.71 GB); a checkpoint-average reading admits UD-IQ3_XXS at 320.5 GiB with the IQ4_NL table and about 19.3 tok/s estimated, 33% faster than UD-Q4_K_XL.

## Sources (URL, read 2026-12-03)

Hugging Face API and model cards:

- HF API model search, `https://huggingface.co/api/models?search=DeepSeek-V4.1-Flash&limit=1000` (918 repos) and seven further queries (V4.1-Flash-1017, V4.1-Flash-GGUF, NVFP4, EXL3, AWQ, GPTQ, DeepSeek-V4.1); 939 unique repos
- HF API blobs for every repo named above, `https://huggingface.co/api/models/<repo>?blobs=true`
- Official 1017 card, `https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017`; config `https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/raw/main/config.json`; commits `https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/commits/main`
- Unsloth card and guide, `https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF`, `https://unsloth.ai/docs/models/deepseek-v4.1-flash`, `https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/raw/main/engram/README.md`
- ISTA-DASLab card, `https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF`
- NVIDIA NVFP4 card, `https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4`; LibertAIDAI card, `https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-NVFP4`
- ggml-org GGUF, `https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1017-GGUF`
- diffbot card, `https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000`; commits `https://huggingface.co/api/models/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000/commits/main`
- PixelML `https://huggingface.co/PixelML/DeepSeek-V4.1-Flash-1017-EXL3-3bpw`; easthambuilds `https://huggingface.co/easthambuilds/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw` and `...-3.75bpw`; bertholomus `https://huggingface.co/bertholomus/DeepSeek-V4.1-Flash-1017-EXL3-4.0bpw`; LibertAIDAI 3.5 `https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw`; Nateemerson `https://huggingface.co/Nateemerson/DeepSeek-V4.1-Flash-1017-EXL3-3bpw-2x-RTX-PRO-6000`; cliecy `https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-EXL3-3bpw-2xRTXPRO6000`
- DwarfStar, `https://huggingface.co/antirez/deepseek-v4.1-flash-gguf`, `https://github.com/antirez/ds4/blob/main/docs/MODELS.md`, `https://github.com/antirez/ds4/blob/main/README.md`
- GRAFT `https://huggingface.co/coolbho3k/DeepSeek-V4.1-Flash-1017-GRAFT-3bpw`; dsx `https://huggingface.co/icecubetr/DeepSeek-V4.1-Flash-1017-dsx-3.0bit`; exlr8 `https://huggingface.co/kindlingai/deepseek-v4.1-flash-exlr8`; nathanmp `https://huggingface.co/nathanmp/DeepSeek-V4.1-Flash-1017-IQ4_KS-GGUF`; mxxm-t `https://huggingface.co/mxxm-t/DeepSeek-V4.1-Flash-1017-GGUF`
- Maya `https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF`; Lucebox `https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF`; Baekpica `https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-VQ-GGUF`; lecore `https://huggingface.co/staccs/DeepSeek-V4.1-Flash-1017-lecore-vq10sh12-GGUF`; TRL-R2 `https://huggingface.co/flaviodelgrosso/deepseek-v4.1-flash-1017-gguf`
- Intel AutoRound `https://huggingface.co/intel-ai/DeepSeek-V4.1-Flash-1017-MXFP4-Mixed-CT-AutoRound`; Orinfer `https://huggingface.co/immiq/DeepSeek-V4.1-Flash-1017-Orinfer-A2-W4A8`
- Pre-1017 GGUFs `https://huggingface.co/vcruz305/DeepSeek-V4.1-Flash-GGUF`, `https://huggingface.co/Solstice-AI/DeepSeek-V4.1-Flash-GGUF`, `https://huggingface.co/JigSawPT/DeepSeek-V4.1-Flash-GGUF`

llama.cpp and engine sources:

- Release b11870, `https://github.com/ggml-org/llama.cpp/releases/tag/b11870` (2026-10-25); latest release v1.1.0, `https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0` (2026-11-26)
- PR #31086 `model: DSV4.1 flash`, `https://github.com/ggml-org/llama.cpp/pull/31086` (merged 2026-10-25); PR #33510 FP8 block-scale recognition, `https://github.com/ggml-org/llama.cpp/pull/33510` (merged 2026-12-02)
- PR #31185 external PLE loading, `https://github.com/ggml-org/llama.cpp/pull/31185` (merged 2026-11-09); PR #33316 MXFP8 pass-through, `https://github.com/ggml-org/llama.cpp/pull/33316` (open, last commit 2026-11-29); Unsloth fork PR #332 `dsv41-mxfp8-pin`, `https://github.com/unslothai/llama.cpp/pull/332` (open, tested on sm_100/B200)
- Measured sm_120 anchors: shi3z, UD-IQ1_S on RTX PRO 6000 Max-Q, `https://github.com/shi3z/deepseekv4.1-a100-custom/blob/1389c9aec45f074dfc647ad6bb6e71111f23083d/results/gguf_iq1s_zeta/README.md`; hanxiao, UD-IQ1_S + DSpark on GCE RTX PRO 6000, `https://github.com/hanxiao/low-budget-high-performance/blob/main/recipes/g4-full.md`
- Issue #32367 sm_120 garbage with op offload, `https://github.com/ggml-org/llama.cpp/issues/32367`; issue #31385 UD-Q4_K_XL load/output failure, `https://github.com/ggml-org/llama.cpp/issues/31385`; issue #30944 cached-prefix corruption, `https://github.com/ggml-org/llama.cpp/issues/30944`
- llama-server flag reference, `https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md`
- vLLM PR #61530, `https://github.com/vllm-project/vllm/pull/61530`; vLLM issues #56837 and #56892, `https://github.com/vllm-project/vllm/issues/56837`, `https://github.com/vllm-project/vllm/issues/56892`; SGLang PR #47935, `https://github.com/sgl-project/sglang/pull/47935`; SGLang issue #31578, `https://github.com/sgl-project/sglang/issues/31578`

Artificial Analysis and secondary:

- Artificial Analysis DeepSeek model list, `https://artificialanalysis.ai/models/creators/deepseek`; OpenRouter 1017 page, `https://openrouter.ai/deepseek/deepseek-v4.1-flash-20261017:nitro`
- Unsloth/ISTA dispute coverage, `https://www.ai-primer.com/engineer/stories/unsloth-deepseek-quants`

Local:

- `/mnt/nas-shared/models/deepseek-ai--DeepSeek-V4.1-Flash-1017` - `ls -la`, `du -sb`, `config.json` (measured 2026-12-03)
- `tmp/refresh-2026-12-03/hf/` - saved API JSON, model cards, PR pages
- `tmp/refresh-2026-12-03/est.py` and `logs-estimate.txt` - decode arithmetic
- `/tmp/ggufhdr_tools/gguf_agg.py` with headers under `/tmp/ggufhdr/` - tensor-type and per-layer size measurements for the Unsloth files (first 7 MB of each shard, read 2026-12-03)

<!-- complete -->
