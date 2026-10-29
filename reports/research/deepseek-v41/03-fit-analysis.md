# DeepSeek V4.1 Flash - fit analysis

Research step 03 of the DeepSeek V4.1 Flash workflow, dated 2026-10-16. It combines the rig survey (`01-rig-survey.md`), the four step-02 reports (`02-hybrid-engines.md`, `02-specialised-engines.md`, `02-datacenter-engines.md`, `02-checkpoints-quality.md`) and the 2026-09-15 note `references/[research] DeepSeek V4.1 Flash.md` into placements, decode estimates and a ranked shortlist. No engine was installed or started. The new local work is the arithmetic in `logs/deepseek-v41-fit-estimate.log` and one fetch of the model's `config.json`.

Number labels: **measured** (by whom, on which hardware), **claimed** (stated by a source without a published method), **estimate** (derived here; the arithmetic is shown). Source codes W1-W40 are web pages, L1-L8 are local files and commands; both lists are at the end.

## Summary

The RTX PRO 6000 and RTX PRO 5000 together raise decode speed only for engines that split layers or experts across the two cards. FreeToken has the fastest single-card V4.1 measurement on this card class (40.5 tok/s on one RTX PRO 6000 Server Edition), but it runs on one GPU only, so the PRO 5000 stays idle. The fastest estimate on the approved pair keeps 2-bit experts almost entirely in VRAM. No engine has run that layout on sm_120 yet, and it has the highest measured quality loss.

| Rank | Engine + checkpoint | Cards | Decode, single user (estimate) | State |
|---|---|---|---|---|
| 1 | ik_llama.cpp (or another llama.cpp V4.1 fork) + IQ2_XXS/Q2_K experts, Q8_0 dense | PRO 6000 + PRO 5000 layer split, 36 of 40 expert layers in VRAM | 38 tok/s (28-59) | No V4.1 run on sm_120; the GGUF must be made or shown to load; KL 0.260 against the official checkpoint |
| 2 | vLLM nightly + `vllm-exl3` + diffbot EXL3 3.0 bpw | TP2 on PRO 6000 + PRO 5000 | 30 tok/s (20-58) | Patched stack measured on 2x RTX PRO 6000 Max-Q under Linux; needs a new plan for a 72 GB rank and TP under WSL2 |
| 3 | FreeToken `main` + official checkpoint | PRO 6000 alone | 23 tok/s (15-47); measured 40.5 elsewhere | Merged code; the WSL2 pinned-memory ceiling is unknown |
| 4 | ik_llama.cpp + Q3_K_M | PRO 6000 + PRO 5000 layer split, 22 GPU layers | 22 tok/s (17-33) | Merged code; sm_120 defect #2519 open |
| 5 | DwarfStar (ds4) + `ds41f-q2` | PRO 6000 alone | 14.5 tok/s (10-30) page-cache mode; 6.6 (5-12) direct I/O | Code accepts V4.1 on one CUDA card; measured 12.03 tok/s elsewhere |

- Joint use raises the central estimate over the PRO 6000 alone by 30% for ik_llama.cpp Q3_K_M (22.2 vs 17.1 tok/s) and by 45% for the 2-bit layout (37.6 vs 25.9 tok/s); for TP2 and KTransformers layouts the x8 link and the all-reduce floor remove most of the gain
- Every placement except ds4 with direct I/O holds 187-447 GiB of a checkpoint larger than 256 GB in host RAM, so every one of them needs the Star Colonel's approval
- The RTX PRO 4000, if freed, adds 4-5% (two more Q3_K_M layers, or the last four 2-bit layers); it has no role for FreeToken, ds4, TP2 or KTransformers
- Three unknowns decide the ranking: the WSL2 pinned-memory ceiling (46.84 GiB proven, 205-353 GiB needed by the FreeToken and vLLM layouts), sm_120 correctness of ik_llama.cpp, and the expert hit rate of FreeToken's GPU cache
- Serving from the PRO 5000 keeps 58-62 GiB of model state resident on the display card for as long as the server runs; this conflicts with "keep CUDA work on it short" unless the approval of 2026-10-16 covers a resident server

## Inputs

### Bytes read per decode token

| Component | Bytes per token | Derivation | Label and source |
|---|---:|---|---|
| Routed experts, official MXFP4 | 4.512 GB | 6 experts × 40 layers × 18,800,640 B; one expert = 288,777,830,400 B / 15,360 | estimate from measured header bytes [L7 checkpoints][W37] |
| Shared expert | 1.417 GB | 40 layers, FP8 with 32×32 scales | header bytes [L7 checkpoints] |
| Attention, indexer, compressor | 5.231 GB | every layer read; upper bound | header bytes [L7 checkpoints] |
| Output head | 1.324 GB | 129,280 × 5,120 × 2 B; the embedding reads one row | `config.json` [W1] |
| Router, mHC, norms, Engram projections | 0.552 GB | all read; upper bound | header bytes [L7 checkpoints] |
| Engram rows | 12,672 B | 48 rows × 264 B (256 FP8 values + 8 UE8M0 scales); 48 = 2 Engram layers × 8 heads × 3 n-gram orders | `engram_n_heads` 8, `engram_head_dim` 256, `engram_max_ngram_size` 4 [W1]; 48 rows [L7 checkpoints] |
| KV and indexer reads | ≤ about 0.045 GB at 1M context | 40 layers × (512 top-k + 128 window) × ≤ 416 B, plus 8 index layers × 16,384 candidate tokens × 128 B, plus block scoring | estimate from `index_topk`, `sliding_window`, `candidate_topk_blocks` × `candidate_block_size`, `index_head_dim` [W1] |
| Total, official precision | 13.04 GB | 4.512 + 8.523 | estimate; agrees with the 16B active decode parameters claimed on the model card [W36] (8.49B routed + 1.42B shared + about 5B attention + 0.66B head) |

KV, indexer and Engram reads are under 0.5% of the weight bytes, so the estimates below count weights only. Engram rows matter through latency, not bytes: a row missing from the page cache is one random read from the virtual disk, whose random-read latency was not measured [L1].

| Checkpoint | One routed expert | Routed bytes per token | Dense bytes per token | Source |
|---|---:|---:|---:|---|
| Official (MXFP4 experts, FP8 dense) | 18.80 MB | 4.512 GB | 8.52 GB | above |
| Q3_K_M GGUF (the 323.4 GiB file listed in llama.cpp PR #28696; `vcruz305` publishes a Q3_K_M of the same size, 347.27 GB, so the two are taken to be the same file) | 16.81 MB (3.80 bits per weight) | 4.034 GB | about 4.2 GB | estimate: (347.27 − 84.62 Engram Q3_K − 4.5 dense) GB / 15,360 [L7 checkpoints][W11][W12] |
| IQ2_XXS + Q2_K experts, Q8_0 dense (`ds41f-q2`, smalinin `IQ2_XXS_GU-Q2_K_Down`) | 9.95 MB | 2.389 GB | about 9.0 GB | [L7 specialised][L7 checkpoints] |
| EXL3 3.0 bpw experts, official dense | 13.27 MB | 3.185 GB | 8.52 GB | estimate: 3.0 / 4.25 of MXFP4 |

### Bandwidth tiers

| Tier | Low set | High set | Basis |
|---|---:|---:|---|
| PRO 6000 VRAM in decode | 654 GB/s | 1,150 GB/s | Low: gpt-oss-120b MXFP4 in llama.cpp, 242.19 tok/s × 2.7 GB per token (E24-H81, measured by this project on this card) [L3]. High: 72B Q4_K_M dense decode, 1,140-1,170 GB/s (E22-H73, measured by this project) [L1] |
| PRO 5000 VRAM | 491 GB/s | 863 GB/s | PRO 6000 figures × 1,344 / 1,792 (published bandwidth ratio [W38]); estimate |
| PRO 4000 VRAM | 245 GB/s | 431 GB/s | × 672 / 1,792; estimate |
| Pinned host-to-device, PRO 6000 | 44.1 GB/s (both cards copying) | 56.7 GB/s (alone) | measured by the rig survey [L1] |
| Pinned host-to-device, PRO 5000 | 27.6 GB/s | 28.8 GB/s | measured by the rig survey [L1] |
| CPU expert compute from host RAM | 50 GB/s | 112 GB/s (86 for ik_llama.cpp) | Low: gpt-oss-120b with all experts on the CPU, 24.31 tok/s (E24-H83, measured by this project) → 1.904 GB of experts / (41.1 − 3.9 ms of GPU time) = 51.2 GB/s, and 49.8 GB/s at 24 CPU layers [L3][L2]. High: 0.75 × 149.6 GB/s measured host read [L1]; 0.75 is the CPU-MoE to STREAM ratio measured by janit on EPYC Rome [W3]. 86 GB/s: midagedev's ik_llama.cpp V4.1 run back-solved, 3.43 GB / (48.6 − 8.7 ms) [W8][L2] |
| FreeToken hybrid miss path (CPU + PCIe) | 82.8 GB/s | 148.5 GB/s | 0.88 × (CPU + PCIe); 0.88 is janit's measured overlap efficiency [W3] |
| Disk read | 3.3 GB/s | 4.2 GB/s | measured sequential 64 MiB direct reads, Hyper-V virtual disk [L1] |
| Page cache to GPU through `pread` | 8 GB/s | 15 GB/s | estimate; one-thread host read measured 18.5 GB/s [L1] |
| All-reduce under WSL2 | 74 µs floor per call | | measured, round E23-H74 [L8] |
| Layer-split hand-off | 40,976 B per token per card boundary | | estimate, `hc_mult` 4 × 5,120 × 2 B + 16 B [L7 datacenter] |

### Other parameters

- **Non-bandwidth time per token, O** - attention arithmetic, indexer, mHC Sinkhorn steps (`hc_sinkhorn_iters` 20 [W1]), kernel launches and synchronisation: 12 ms in the low set, 3 ms in the high set. Basis: FreeToken's 40.5 tok/s (24.7 ms) against 22.9 ms of bandwidth time at hit share 0.45 leaves about 2 ms [W2][L2]; vLLM TP8 without speculation at 90.0 tok/s on 8x RTX PRO 6000 Server Edition (11.1 ms, measured by xzwgit) against 1.4 ms of weight reads per card leaves under 10 ms including 80 all-reduces [W41]; midagedev's run bounds O at 17 ms for ik_llama.cpp (48.6 − 8.7 ms GPU − 22.9 ms for 3.43 GB at 149.6 GB/s), if that host reads RAM no faster than this one [W8]. Engines without decode CUDA graphs fall outside this range: vLLM eager decoded 8.2 tok/s where CUDA graphs gave 64.0 on 4x RTX PRO 6000 [W26]
- **Expert cache hit share h** (FreeToken, ds4, JigSawPT fork) - low set: the cached fraction of the 15,360-expert pool (no reuse benefit); high set: 0.87 for ds4 at about 48% cached, 0.60 for FreeToken at 27%, 0.45 at 18%. Basis for 0.87: ds4 PR #1190 decoded 12.03 tok/s (83.1 ms) on an RTX PRO 6000 Server Edition with about half the pool planned [W16]; after 7.8 ms dense, 1.8 ms hits and 3-12 ms O, 61-70 ms remain for misses, which at 4.2-7 GB/s is 0.26-0.49 GB, a miss share of 11-21% (estimate; the PR author's disk rate is not stated). The FreeToken values scale this by judgement and are estimates
- **VRAM fill limit** - at most 90% of each card's total. Above that, CUDA virtual-memory oversubscription thrashed without an error and decode fell to 0.55x (E24-H83, measured by this project) [L3]
- **Per-card reserves for llama.cpp-family layouts** - 3 GiB compute buffers and 1 GiB KV per card (estimate); the PRO 5000 also keeps 2 GiB for the display and its 0.9 GiB already in use [L1]
- **Usable VRAM** - PRO 6000: 95.6 GiB total, 86.0 GiB at the 90% limit, 60.3 GiB while the other project holds 25.7 GiB; PRO 5000: 71.7 GiB total, 61.6 GiB after the 90% limit and the display share; PRO 4000: 21.5 GiB if freed [L1]
- **Host RAM** - 503.2 GiB total, 447-449 GiB available on 2026-10-16 [L1][L7 hybrid]

## Engine and checkpoint combinations

| ID | Engine | Checkpoint | Cards | State on sm_120 under WSL2 | Source |
|---|---|---|---|---|---|
| A | FreeToken `main` (PR #603, merged 2026-10-07) | Official, 475.3 GiB | PRO 6000 alone (one GPU per process) | Close: measured on an RTX PRO 6000 Server Edition under Linux; FreeToken ran Qwen3.8 under WSL2 on this host (r11) | [W2][W4][L4] |
| B | ik_llama.cpp (PR #2455, merged 2026-09-21) | Q3_K_M GGUF, 323.4 GiB, self-converted or the PR #28696 file if it loads | PRO 6000 + PRO 5000 layer split, experts of the rest on the CPU | Close, with a correctness risk: #2519 (NaN logits, illegal memory access with MXFP4 experts on sm_120; garbage on long prompts with all experts on the CPU) is open | [W8][W9] |
| C | ik_llama.cpp, or the smalinin llama.cpp fork | IQ2_XXS/Q2_K experts, Q8_0 dense, FP8 or Q8_0 Engram (340.6-345.9 GiB) | PRO 6000 + PRO 5000 layer split, 36 of 40 expert layers in VRAM | Unproven: no V4.1 2-bit run on sm_120; which file loads in which engine is not established | [W8][W13][L7 checkpoints] |
| D | DwarfStar (ds4) at `fc80bd6` | `ds41f-q2`, 340.6 GiB | PRO 6000 alone; the engine rejects V4.1 on more than one GPU | Close: code accepts V4.1 on one CUDA card; build with `make cuda CUDA_ARCH=sm_120`; measured 12.03 tok/s on an RTX PRO 6000 Server Edition | [W14][W15][W16] |
| X | vLLM nightly `5555a2d8` + `vllm-exl3` + recipe patches | diffbot EXL3 3.0 bpw experts, INT4 Engram, 309.3 GiB | TP2 on PRO 6000 + PRO 5000 | Close with effort: measured on 2x RTX PRO 6000 Max-Q (sm_120) under Linux; the published plan is sized for two 96 GB cards | [W22] |
| E | vLLM `main` + PR #60762 (open), `--cpu-offload-gb`, Engram in pinned host memory | Official | PP2 on both cards, or PRO 6000 alone | Far: stock startup fails on sm_120 without #60762; Engram under pipeline parallelism was left out of scope (PR #56512); no V4.1 PP run published; WSL2 pinned memory needs `VLLM_WSL2_ENABLE_PIN_MEMORY=1` | [W25][W27][W28] |
| F | KTransformers community build (SGLang `dsv4.1` tree + kt-kernel patch) | Official | TP2 on both cards with experts on the CPU, or PRO 6000 alone | Far: not upstream (issue #2213 open); run only under native Linux; needs `/sys` and `sysctl` writes | [W29][W30] |
| G | JigSawPT llama.cpp fork, branch `dsv41-porte` | JigSawPT MXFP4 GGUF, 467.3 GiB | PRO 6000 alone | Far: tested on Windows only, "Linux is untested on this branch" | [W31] |
| H | fastllm (PR #727, merged 2026-09-13) | Official or NVFP4 | PRO 6000, or layer split | Blocked by host RAM: about 520 GB resident claimed against 447-449 GiB available | [W32] |
| - | FreeToken PR #460 | LibertAIDAI NVFP4 | One GPU | Superseded by #603; eager only; measured about 4.3-4.4 tok/s on an RTX 5090 under WSL2 | [W6] |

Excluded, with the reason from the step-02 reports:

| Engine or recipe | Reason | Source |
|---|---|---|
| LvLLM | About 590 GB peak resident claimed; 540.3 GB total RAM here | [W33] |
| cortiq | Vulkan only; no NVIDIA Vulkan driver in this environment (`ls /usr/share/vulkan/icd.d /etc/vulkan/icd.d`) | [W34][L7 specialised] |
| SGLang `main` | Fails at attention initialisation on 8x RTX PRO 6000; fix PR #39914 open | [W40] |
| SGLang TP4 (sybil-solutions) and tacos4me pruned TP2 | Need four 96 GB cards, or 87 GiB per TP rank (174.4 GiB / 2); pruning changes output | [W39][L7 datacenter][L7 checkpoints] |
| TensorRT-LLM | V4.1 validated on GB300 only; v1.4.0rc0 lists an illegal-memory-access crash for DeepSeek MLA models on SM120 | [L7 datacenter] |
| 0xSero `dsv41-flash-offload` | sm_86 only | [L7 hybrid] |
| Lucebox, cachedMoE, MLX engines, ds41rt | CUDA refused for V4.1, RADV only, Apple only, four DGX Spark workers | [L7 specialised][L7 hybrid] |
| EXL3 2.0 bpw TP2 packs (satgeze, nktlabs) | Same stack as X with smaller experts; diffbot's withdrawn 2.0 bpw pack measured KL 0.361; satgeze is abliterated | [L7 checkpoints] |

## Placements

The main configuration plans with the full PRO 6000. Values in brackets apply while the other project's process holds 25.7 GiB on the PRO 6000 (survey, 18:53). GiB unless stated.

| ID | PRO 6000 | PRO 5000 | Host RAM | Disk copy | Host-RAM approval | Context capacity | Startup (estimate) |
|---|---|---|---|---|---|---|---|
| A FreeToken | 9.2 dense + 1-11 KV + 73.3 expert slots (4,188 slots, 27.3% of the pool) ≈ 95 [47.7 slots, 2,719, 17.7%] | idle | 269 experts + 6 Engram scales ≈ 275 (claimed [W3]), pinned as far as WSL2 allows; up to 172 more as Engram page cache | 475.3 official; Engram rows stream from its shards | Required: up to 447 of a 510 GB checkpoint | 1,048,576 tokens; packed KV under 1 GiB at 1M (claimed [W4]); the #460 document gave 3.5-11.2 GiB with window state [W6]; each GiB of KV costs about 57 slots | 3-5 min: 269 GiB at 1.19-2.0 GiB/s = 134-226 s (rates: r11 FreeToken 63.3 GiB in 53 s on this host [L4]; #460 285 GiB in 144-151 s [W6]) + about 45 s weights, KV and CUDA graphs [L4]; first-launch JIT not measured |
| B ik Q3_K_M | 13 layers × 6.01 = 78.1 + 2.1 dense + 1 KV + 3 buffers = 84.2 (88%) [9 layers, 60.2 + 25.7 other = 90%] | 9 layers = 54.1 + 6.1 = 60.2, with display 63.1 of 71.7 (88%) | 18 CPU layers × 6.01 = 108.2 + Engram Q3_K 78.8 = 187, through mmap [22 layers: 211] | 323.4 GGUF | Required: 187-211 of a 347 GB checkpoint | KV f16 or q8_0, about 1.8-3.6 KB per token (estimate, 2-4x the packed 890 B) → 0.6-1.2M tokens in the 2 GiB reserved; issue #2683 reports context loss above about 200K [W10] | 1-2 min: 136 GiB to the GPUs at 1.19-2.0 GiB/s = 68-115 s; the GGUF must exist first (download 347 GB, or convert and quantise 510 GB; not estimated) |
| C ik Q2 | 21 layers × 3.56 = 74.8 + 4.6 dense + 4 = 83.4 (87%) [14 layers, 58.0 + 25.7 = 87%] | 15 layers = 53.4 + 7.8 = 61.2, with display 64.1 (89%) [14 layers, 58.0] | 4 CPU layers = 14.2 + Engram 188.8 (FP8) or 194.6 (Q8_0) = 203-209 [12 CPU layers: 232-237] | 340.6-345.9 GGUF | Required: 203-237 of a 366-371 GB checkpoint | As B | 1-2 min: 137 GiB to the GPUs = 68-115 s |
| D ds4, direct I/O | 9.4 non-routed + about 68 expert cache (about 7,300 slots, 48%) + 7.1 prefill reserve + about 3 context; ds4 leaves 8 free [about 42 cache, 4,500 slots, 29%] | idle | Staging buffers only | 340.6 GGUF | Not required | 4,096 tokens in the PR #1190 run; 32K-64K measured on DGX Spark; issue #847 (V4 Flash on an RTX PRO 6000): illegal memory access above about 32K-token prefills → ≤ 32K until tested [W18] | Under 1 min to serve (9.4 GiB read); the cache fills during the first requests |
| Dp ds4, page-cache mode (`DS4_CUDA_NO_DIRECT_IO=1 DS4_CUDA_KEEP_MODEL_PAGES=1`) | as D | idle | Up to 340.6 page cache | 340.6 | Required: 340.6 of a 366 GB checkpoint | as D | as D; page cache warms over the first requests |
| X vLLM + EXL3 TP2 | rank of about 61.6: 8 dense and draft + 44 experts + 9.6 KV, graphs, workspace (estimate; the TP rank size follows the PRO 5000) | same as the PRO 6000 rank | Cold experts about 102 (54% of 189.84) + INT4 Engram 103 = about 205, pinned | 309.3 | Required: about 205 of a 332 GB checkpoint | Not stated by the publisher | Disk floor 79-101 s for 309 GiB; vLLM compile and FlashInfer autotune add tens of minutes on the first boot (over 50 min reported [W26]) |
| E vLLM PP2 | 74.6 weights + 20 KV, graphs [49.9 + 20] | 48.8 + 20 | 163.6 routed experts + 183-189 Engram = 347-353, pinned [371-377] | 475.3 | Required: 347-377 of a 510 GB checkpoint | Not derivable: the V4.1 FP8 KV record on sm_120 is larger than 890 B; 4x RTX PRO 6000 at TP4 held 214,991 tokens [L7 datacenter] | First boot 75-90 min (claimed, DGX Station recipe [W24]); about 7 min with the compile cache kept (claimed) |
| F KTransformers | about 15: dense half, 5 hot experts per layer (3.5), KV pool | about 15 | All 269 routed experts + Engram RAM cache; the build reports 328 of 337 GB on 2 MB pages and "476 GB loaded and pinned" [W29] | 475.3 | Required: at least 275 | 1,048,576-token pool on 16 GB cards (measured by 05yuki [W29]) | Cold launch 243 s on the publisher's host [W29]; here at least 69-88 s for the experts at the disk rate |
| G JigSawPT fork | 60-70 expert cache + 9.2 dense | idle | Pinned RAM tier (bounded by the WSL2 pin ceiling) + Engram FP8 page cache 188.8 | 467.3 | Required | Not stated | Not stated |
| H fastllm | about 15 | idle (layer split possible) | About 520 GB claimed | 475.3 | Does not fit | 890 B per token with `fp4_e2m1` KV | Not stated |

Placements on the PRO 6000 alone (comparison for B and C):

| ID | PRO 6000 | Host RAM | Note |
|---|---|---|---|
| B6 ik Q3_K_M | 12 layers = 72.1 + 4.2 dense + 4 = 80.3 [8 layers] | 28 layers × 6.01 + 78.8 = 247 [271] | Approval required |
| C6 ik Q2 | 20 layers = 71.2 + 8.4 dense + 4 = 83.6 (87%) | 20 layers × 3.56 + 188.8-194.6 = 260-266 | Approval required |
| E6 vLLM | 74.6 weights + 20 | 212.4 experts + 183-189 Engram = 395-401, pinned | Approval required; above the "roughly 50%" WDDM pin cap that vLLM's source claims, if the Windows host has 512 GiB [W27] |

## Decode estimates

Each estimate adds the time to read each tier's bytes at that tier's rate, plus O. The low set uses the low rates, the low hit share and no overlap; the high set uses the high rates, the high hit share and, where the engine overlaps them, GPU work with host work. Times in ms; the full term list is in `logs/deepseek-v41-fit-estimate.log` [L2].

| ID | Low set arithmetic | Low | High set arithmetic | High | Central |
|---|---|---:|---|---:|---:|
| A FreeToken, PRO 6000 empty | 8.523/654 = 13.03 + hits 0.273 × 4.512/654 = 1.88 + misses 0.727 × 4.512/82.8 = 39.62 + 12 = 66.5 | 15.0 | (8.523 − 1.417)/1,150 = 6.18 + max(shared + hits 3.59, misses 0.40 × 4.512/148.5 = 12.15) + 3 = 21.3 | 46.9 | 22.8 |
| A' FreeToken, 25.7 GiB held | 13.03 + 1.22 + 0.823 × 4.512/82.8 = 44.85 + 12 = 71.1 | 14.1 | 6.18 + max(3.00, 0.55 × 4.512/148.5 = 16.71) + 3 = 25.9 | 38.6 | 20.6 |
| A0 FreeToken, no pinned memory (all misses on the CPU) | misses at 50 GB/s = 92.5 | 10.8 | misses at 112 GB/s = 40.8 | 24.5 | 15.0 |
| B ik Q3_K_M, joint | dense 2.1/654 + 2.1/490.5 = 7.49 + 13 × 100.8 MB/654 = 2.00 + 9 × 100.8 MB/490.5 = 1.85 + 18 × 100.8 MB/50 = 36.30 + 12 = 59.6 | 16.8 | 4.26 + 1.14 + 1.05 + 18 × 100.8 MB/86 = 21.11 + 3 = 30.6 | 32.7 | 22.2 |
| B' ik Q3_K_M, joint, 25.7 GiB held (9 + 9 GPU, 22 CPU) | 67.1 | 14.9 | 34.9 | 28.7 | 19.6 |
| B6 ik Q3_K_M, PRO 6000 alone | 4.2/654 = 6.42 + 1.85 + 28 × 100.8 MB/50 = 56.47 + 12 = 76.7 | 13.0 | 3.65 + 1.05 + 32.83 + 3 = 40.5 | 24.7 | 17.1 |
| C ik Q2, joint | dense 4.95/654 + 4.05/490.5 = 15.83 + 21 × 59.7 MB/654 = 1.92 + 15 × 59.7 MB/490.5 = 1.83 + 4 × 59.7 MB/50 = 4.78 + 12 = 36.3 | 27.5 | 9.00 + 1.09 + 1.04 + 4 × 59.7 MB/86 = 2.78 + 3 = 16.9 | 59.1 | 37.6 |
| C' ik Q2, joint, 25.7 GiB held (14 + 14 GPU, 12 CPU) | 45.4 | 22.0 | 22.2 | 45.1 | 29.6 |
| C6 ik Q2, PRO 6000 alone (20 GPU, 20 CPU) | 9.0/654 = 13.76 + 20 × 59.7 MB/654 = 1.83 + 20 × 59.7 MB/50 = 23.89 + 12 = 51.5 | 19.4 | 7.83 + 1.04 + 13.89 + 3 = 25.8 | 38.8 | 25.9 |
| D ds4, direct I/O | 13.76 + hits 0.75 × 2.389/654 = 2.74 + misses 0.25 × 2.389/3.3 = 180.97 + Engram 5 + 12 = 214.5 | 4.7 | 7.83 + 1.81 + 0.13 × 2.389/4.2 = 73.94 + 0.5 + 3 = 87.1 | 11.5 | 6.6 |
| D' ds4, direct I/O, 25.7 GiB held (h 0.60 / 0.75) | 322.5 | 3.1 | 155.1 | 6.4 | 4.2 |
| Dp ds4, page-cache mode | 13.76 + 2.74 + 0.25 × 2.389/8 = 74.65 + 1 + 12 = 104.2 | 9.6 | 7.83 + 1.81 + 0.13 × 2.389/15 = 20.70 + 0.2 + 3 = 33.5 | 29.8 | 14.5 |
| X vLLM + EXL3 TP2 (hit share 0.75 / 0.85) | per rank (8.523 + 0.75 × 3.185)/2/490.5 = 11.12 + cold 0.25 × 3.185/2/27.6 = 14.43 + all-reduce 12 + 12 = 49.5 | 20.2 | max(6.51, cold 0.15 × 3.185/2/28.8 = 8.29) + 80 × 74 µs = 5.9 + 3 = 17.2 | 58.2 | 30.0 |
| X' same, 25.7 GiB held (0.70 / 0.82) | 52.3 | 19.1 | 18.9 | 53.0 | 28.1 |
| E vLLM PP2 | dense 15.20 + resident 3.22 + offloaded 12 × 112.8 MB at half the copy rate on each link = 141.75 + 12 = 172.2 | 5.8 | 8.65 + 1.83 + 70.88 + 3 = 84.4 | 11.9 | 7.8 |
| E6 vLLM, PRO 6000 alone (8 resident, 32 offloaded layers) | 153.7 | 6.5 | 74.9 | 13.4 | 8.7 |
| F KTransformers, joint TP2 (GPU share 0.05 / 0.10) | max(4.26/654, 4.26/490.5) = 8.69 + all-reduce 6 + CPU 0.95 × 4.512/50 = 85.73 + 12 = 112.4 | 8.9 | 4.94 + 3 + 0.90 × 4.512/112 = 36.26 + 3 = 47.2 | 21.2 | 12.5 |
| F6 KTransformers, PRO 6000 alone | 110.8 | 9.0 | 46.7 | 21.4 | 12.7 |
| G JigSawPT fork (h 0.24 / 0.60) | 13.03 + 1.66 + misses 0.76 × 4.512/10 = 342.92 + 12 = 369.6 | 2.7 | 7.41 + 2.35 + 0.40 × 4.512/56.7 = 31.83 + 3 = 44.6 | 22.4 | 4.8 |
| H fastllm, all experts on the CPU | 13.03 + 4.512/50 = 90.24 + 12 = 115.3 | 8.7 | 7.41 + 40.29 + 3 = 50.7 | 19.7 | 12.1 |

Central = 2,000 / (T_low + T_high), the rate at the mean of the two times.

- FreeToken at hit share 0.45 with every other high-set value gives 25.9 ms (38.6 tok/s) [L2]. The 40.5 tok/s measured on the Server Edition therefore needs a hit share of about 0.45 or more, or host RAM faster than the 149.6 GB/s measured here
- ds4 with direct I/O spends 74-181 of its 87-215 ms reading misses from the virtual disk; page-cache mode moves those reads to RAM and is the only ds4 layout above 10 tok/s
- KTransformers in the published layout (5 hot experts per layer) is bound by CPU bandwidth; if its GPU expert count can be raised so that half of all expert reads hit VRAM, the joint estimate becomes 13.9-37.0 tok/s (central 20.2) [L2]; whether the community build allows this was not established
- vLLM with whole-layer offload is bound by PCIe: half of the offloaded reads cross the x8 link at half the x16 rate, so the second card does not raise the bound (the step-02 datacenter report reached the same 12-14 tok/s ceiling [L7 datacenter])

### Comparison with measured V4.1 numbers

| ID | Measured number | Hardware and conditions | Measured by | Estimate here |
|---|---|---|---|---|
| A | 40.52 / 40.68 tok/s, batch 1, CUDA graphs, 128 output tokens | 1x RTX PRO 6000 Server Edition 96 GiB, 4,188 expert slots, host RAM 249 or 499 GiB | jason-fxz [W2][W3] | 15.0-46.9 (central 22.8); the measurement sits at the top |
| A (PR #460) | about 4.3-4.4 tok/s (derived from wall times) | RTX 5090, eager, WSL2, 512 GiB | ArqAlice [W6] | Not comparable: eager execution, 5% of the pool cached |
| B | 20.41-20.73 tok/s, Q3_K_M, 6 expert layers on GPU | RTX A6000 + RTX 3090 (sm_86), TR PRO 5975WX, 251 GB | midagedev [W8] | 16.8-32.7 with 22 layers on GPU; the B_cpu high value was taken from this run |
| B, all experts on CPU | about 19 tok/s, output incorrect on longer prompts | 2x RTX PRO 6000 + 2x RTX 5090 + RTX 5070 Ti, EPYC 7C13 | NordicGoose [W9] | Correctness, not speed, is the risk |
| C | tg32 35.70 tok/s, Q2_K_Protected (Q2_K/Q3_K experts) | six GPUs, models not stated | smalinin [W13] | 27.5-59.1; no measurement with IQ2_XXS experts |
| D | 12.03 tok/s, 64 output tokens, ctx 4096 | RTX PRO 6000 Server Edition, disk not stated | ds4 PR #1190 author [W16] | 4.7-11.5 with this host's 3.3-4.2 GB/s disk |
| X | 74.4 tok/s at a 2K prompt (2026-10-15 plan), 159 on agentic sessions, both with DSpark | 2x RTX PRO 6000 Max-Q, Linux, 30% of experts in host RAM | diffbot [W22] | 20.2-58.2 without DSpark, with 54% of experts in host RAM and TP under WSL2 |
| F | 27.6-28.0 tok/s | 2x RTX 5070 Ti, 2x EPYC 7452 (16 DDR4 channels), 512 GB | 05yuki [W29] | 8.9-21.2 on one socket measured at 149.6 GB/s |
| G | 5.12 buffered, 8.9-10.0 direct I/O, 21.27 with experts resident | RTX 5090, 125.7 GiB RAM, Windows | JigSawPT [W31] | 2.7-22.4 |
| H | 12.7-13.1 tok/s single card; 16.75 with PR #753 | RTX 3090 Ti, EPYC 7C13 (AVX2), 943 GB | igerry [W32] | 8.7-19.7, if it fitted |

No V4.1 measurement under WSL2 on an RTX PRO card was found in the step-02 reports.

## Ranking

Sorted by central decode estimate, then by feasibility (merged code, kernel support on sm_120, effort). Rates are for the main configuration where the engine can use both cards, otherwise for the PRO 6000 alone.

| Rank | ID | Central (range), tok/s | Merged code | sm_120 kernels | Effort | Quality against official |
|---|---|---|---|---|---|---|
| 1 | C | 37.6 (27.5-59.1) [29.6 held] | ik_llama.cpp merged; smalinin fork unreviewed | IQ2/Q2_K CUDA kernels exist; V4.1 graph on sm_120 has #2519 open | High: a loadable 2-bit GGUF must be found or produced (IQ2_XXS needs an importance matrix) | KL 0.260, top-1 78.3%, perplexity +14.9% (DwarfStar Q2, Lucebox protocol) [W21] |
| 2 | X | 30.0 (20.2-58.2) [28.1] | No: vLLM nightly + recipe patches + out-of-tree plugin | Yes, measured on sm_120 Max-Q cards | High: new hot/cold plan for a 61.6 GiB rank, NCCL under WSL2, about 205 GiB pinned | KL 0.0545 neutral text (AtomicChat protocol; official run twice: 0.0160) [W23] |
| 3 | A | 22.8 (15.0-46.9) [20.6]; measured 40.5 elsewhere | Yes | Yes, measured on an RTX PRO 6000 | Low: one download, one launch | None in the experts and dense weights (official checkpoint) |
| 4 | B | 22.2 (16.8-32.7) [19.6] | Yes | #2519 open for MXFP4 experts; K-quant experts on sm_120 untested | Medium: Q3_K_M GGUF to obtain or convert | Not published |
| 5 | Dp / D | 14.5 (9.6-29.8) / 6.6 (4.7-11.5) | Yes (single-GPU path) | Yes with `make cuda CUDA_ARCH=sm_120`; #847 open | Low | KL 0.260 (same expert types as C) [W21] |
| 6 | F | 12.5 (8.9-21.2) | No (community patch) | Source build for sm_120 | High | None in experts |
| 7 | H | 12.1 (8.7-19.7) | Yes | Not tested on sm_120 | Blocked by host RAM | None in experts |
| 8 | E | 7.8 (5.8-11.9); E6 8.7 | No: PR #60762 open | FlashInfer 0.7.1+ has the sm_120 kernels | High | None |
| 9 | G | 4.8 (2.7-22.4) | No (fork) | Untested on Linux | Medium | None in experts |

## What the RTX PRO 4000 adds if freed

| ID | Change with the PRO 4000 (24 GB, Gen5 x16, 672 GB/s published) | Central, tok/s |
|---|---|---|
| A FreeToken | None; one GPU per process | 22.8 |
| B ik Q3_K_M | 2 more expert layers on the PRO 4000 (21.5 GiB at the 90% limit − 0.5 dense − 0.3 KV − 2.5 buffers = 18.2 GiB) | 22.2 → 23.1 (+4%) |
| C ik Q2 | The last 4 expert layers move to the PRO 4000; no expert stays on the CPU | 37.6 → 39.6 (+5%) |
| D ds4, F KTransformers | None; ds4 rejects V4.1 on several GPUs, KTransformers splits by TP | unchanged |
| X vLLM TP2 | None; TP shards are equal, so a 24 GB rank would cap all ranks | unchanged |
| E vLLM PP | A third stage could hold about 2 more resident layers; no V4.1 pipeline run exists | under 5% (estimate) |

Source: [L2] rows B+4 and C+4.

## Shortlist

### 1. ik_llama.cpp + 2-bit experts across both cards (C)

- **Placement** - PRO 6000: 21 expert layers (74.8 GiB) + dense share; PRO 5000: 15 layers (53.4 GiB); host: 4 expert layers + Engram 189-195 GiB through mmap (203-209 GiB, approval required); disk: 341-346 GiB GGUF
- **Estimate** - 37.6 tok/s central (27.5-59.1); 29.6 while the other project holds 25.7 GiB; 25.9 on the PRO 6000 alone
- **Blockers** - no V4.1 2-bit run on sm_120 in any engine; #2519 (NaN, illegal memory access on sm_120); no 2-bit GGUF is known to load in ik_llama.cpp's `deepseek41` architecture; layout needs the PRO 6000 free of the other project's process; quality loss is the largest measured (KL 0.260); 61 GiB of model state on the display card (64.1 GiB with the display share)
- **Claims to verify**
  - ik_llama.cpp produces correct logits on sm_120 with IQ2_XXS/Q2_K experts on CUDA; #2519 names MXFP4 experts, but the same issue also reports garbage on long prompts with all experts on the CPU of an sm_120 host
  - A 2-bit V4.1 GGUF loads in ik_llama.cpp: the smalinin file uses a llama.cpp fork's metadata, the ds4 file uses DwarfStar's, and a self-made IQ2_XXS file needs an importance matrix computed on this 552B model
  - 36 of 40 expert layers (3.56 GiB each) plus 8.4 GiB Q8_0 dense, 2 GiB KV and 6 GiB compute buffers stay under 90% fill on both cards
  - llama.cpp-family V4.1 decode reaches at least 654 GB/s on the PRO 6000 (57% of the 1,150 GB/s dense figure, as gpt-oss-120b did in E24-H81) and the non-bandwidth time per token stays at or below 12 ms with mHC (20 Sinkhorn steps per layer), the indexer and the compressor
  - KL 0.260 (DwarfStar Q2, Lucebox protocol) describes the file actually served; the smalinin file has no published KL and a different importance matrix
  - Layer split across the WSL2 pair costs one 40,976-byte hop per token and no more than about 0.1 ms

### 2. vLLM + EXL3 3.0 bpw at TP2 (X)

- **Placement** - each rank about 61.6 GiB (the PRO 5000 sets the rank size): 44 GiB of the hottest experts (about 46% of 189.84 GiB) + dense + KV and graphs; about 205 GiB pinned host memory for cold experts and INT4 Engram (approval required); disk 309.3 GiB
- **Estimate** - 30.0 tok/s central (20.2-58.2) without DSpark; the publisher's 74.4-159 tok/s include DSpark, two 96 GB ranks and native Linux
- **Blockers** - plan sized for two 96 GB cards; vLLM nightly with recipe patches and an out-of-tree plugin; NCCL under WSL2 needs `NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0`, a 4 GiB `/dev/shm` remount and `NCCL_P2P_DISABLE=1` for an asymmetric pair; about 205 GiB pinned against 46.84 GiB proven; TP2 under WSL2 ran at about 0.5x one card for a model that fits one card (E24-H85) [L8]
- **Claims to verify**
  - The diffbot hot/cold planner can produce a plan for a 61.6 GiB TP rank (46% of experts on GPU instead of 70%), and the hottest 46% of experts serve 75-85% of expert reads
  - vLLM nightly `5555a2d8` + `vllm-exl3` starts TP2 under WSL2 on a 96 GB + 72 GB pair with the E23 NCCL settings and `VLLM_WSL2_ENABLE_PIN_MEMORY=1`
  - WSL2 pins about 205 GiB (cold experts + INT4 Engram); vLLM's source claims a WDDM cap of "roughly 50%" of physical RAM
  - Cold-expert reads on the PRO 5000 rank run at the 28.8 GB/s x8 copy rate through UVA, and the 80 all-reduces per token cost 5.9-12 ms
  - The publisher's 74.4 tok/s (2K prompt) includes DSpark; the estimate here excludes it, and DSpark gains under host-resident cold experts are not measured
  - KL 0.0545 (AtomicChat protocol) applies to the served pack after the re-plan, since only placement changes

### 3. FreeToken `main` + official checkpoint on the PRO 6000 (A)

- **Placement** - PRO 6000: 9.2 GiB dense + KV + 4,188 expert slots (73.3 GiB); PRO 5000 idle; host about 275 GiB expert banks and scales plus up to 172 GiB Engram page cache (approval required); disk 475.3 GiB
- **Estimate** - 22.8 tok/s central (15.0-46.9); measured 40.5 tok/s on a Server Edition card; 15.0 central if WSL2 cannot pin the expert banks
- **Blockers** - WSL2 pinned-memory ceiling unknown (269 GiB needed for no CPU-decode layer, 46.84 GiB proven; PR #233 probe open); no V4.1 run under WSL2; DSpark and MTP not served; Max-Q at 300 W throttled at 91 °C in a 30-minute decode run (DEF-ENV-12) [L6]
- **Claims to verify**
  - FreeToken `main` after #603 starts V4.1 under WSL2 on the Max-Q card with driver 616.92, torch 2.14.1 and nvcc 13.2 (its stated requirements are driver r580+, CUDA 13, torch 2.14.1)
  - The slot count on the Max-Q equals the 4,188 measured on the Server Edition; with 25.7 GiB held it falls to about 2,719
  - The expert-cache hit share with 4,188 slots is 0.45 or higher on real prompts; below that the estimate stays under 39 tok/s
  - `--moe-cpu-layers auto` and the pin budget leave enough layers on the PCIe path; with no pinned banks the estimate falls to 10.8-24.5 tok/s
  - The CPU executor uses AVX-512 on Zen 4 (`ft bench bw --isa` exists; the instruction sets are not documented)
  - Engram rows missing the 172 GiB page cache cost little on the virtual disk, whose random-read latency is unmeasured

### 4. ik_llama.cpp + Q3_K_M across both cards (B)

- **Placement** - PRO 6000: 13 expert layers (78.1 GiB); PRO 5000: 9 layers (54.1 GiB); host: 18 layers + Engram Q3_K = 187 GiB through mmap (approval required); disk 323.4 GiB
- **Estimate** - 22.2 tok/s central (16.8-32.7); 17.1 on the PRO 6000 alone
- **Blockers** - #2519 open; #2683 context loss above about 200K tokens; Q3_K_M must be downloaded or produced (official 475 GiB + Q8_0 intermediate 473 GiB + Q3_K_M 323 GiB exceed the 1.3 TB free unless done in steps); no published KL for Q3_K_M
- **Claims to verify**
  - K-quant experts on CUDA sm_120 give the same perplexity as the CPU path in ik_llama.cpp (open question 4 of `02-specialised-engines.md`)
  - The `vcruz305` Q3_K_M file (built for a llama.cpp fork) loads in ik_llama.cpp, or midagedev's 323 GiB Q3_K_M recipe can be reproduced
  - CPU expert throughput with ik_llama.cpp on this host is 50-86 GB/s; 50 comes from mainline llama.cpp on gpt-oss-120b here (E24-H83), 86 from a different host
  - 13 + 9 layers of 6.01 GiB fit under 90% fill with 4 GiB of buffers and KV per card
  - Engram Q3_K tables (78.8 GiB) stay in the page cache, so row lookups never touch the disk after warm-up

### 5. ds4 + `ds41f-q2` on the PRO 6000 (D, Dp)

- **Placement** - PRO 6000: 9.4 GiB non-routed + about 68 GiB expert cache; direct I/O keeps the model off host RAM (no approval needed); page-cache mode holds up to 340.6 GiB in RAM (approval required); disk 340.6 GiB
- **Estimate** - 6.6 tok/s central (4.7-11.5) with direct I/O; 14.5 (9.6-29.8) in page-cache mode; measured 12.03 on a Server Edition card with an unknown disk
- **Blockers** - V4.1 on a discrete card is undocumented; no WSL2 run; direct I/O on the Docker overlay or ext4 volume not checked; #847 above about 32K-token prefills; random-read rate of the virtual disk unmeasured; 2-bit quality loss as in C
- **Claims to verify**
  - `make cuda CUDA_ARCH=sm_120` builds on `main` at `fc80bd6` and the V4.1 gate accepts the Max-Q card under WSL2
  - Reads of about 10 MB per expert from the Hyper-V virtual disk run near the 3.3-4.2 GB/s measured for 64 MiB sequential reads
  - The hit share is 0.75-0.87 with about 48% of experts cached; it was back-calculated from PR #1190 and PR #1180, not measured
  - Page-cache mode (`DS4_CUDA_NO_DIRECT_IO=1 DS4_CUDA_KEEP_MODEL_PAGES=1`) serves misses at 8-15 GB/s; the +52% gain was measured on V4 Flash with 2x RTX 4060 Ti [W19]
  - The #847 top-k illegal memory access does not occur for V4.1, or `DS4_CUDA_NO_TOPK_STREAM=1` avoids it

## Corrections to the 2026-09-15 note

| 2026-09-15 statement | Finding on 2026-10-16 | Source |
|---|---|---|
| "Every weight in VRAM - not possible" | Still true for 4-bit experts. With 2-bit experts the non-Engram part is 151.4-151.8 GiB; the PRO 6000 and PRO 5000 hold 36 of 40 expert layers at the 90% fill limit, all 40 with the PRO 4000; Engram stays in host RAM | [L7 checkpoints][L2] |
| FreeToken PR #460 on the PRO 6000: about 75 GiB for expert slots, about 26% of the pool | `main` (#603) measured 4,188 slots = 73.3 GiB = 27.3% on a free 96 GiB card, which agrees; host RAM is about 275 GiB plus Engram page cache, not 382.32 GiB | [W2][W3] |
| No decode estimate for this workstation | 13.04 GB read per token at official precision (4.51 GB routed, 8.52 GB dense); FreeToken 15.0-46.9 tok/s on the PRO 6000 (estimate) | [L2] |
| "vLLM or SGLang multi-card - blocked"; the working deployment uses four 96 GB cards | vLLM with an EXL3 3.0 bpw pack runs TP2 on two RTX PRO 6000 Max-Q (Linux, 74.4-159 tok/s); with a 72 GB second card the plan must be re-sized. vLLM PP2 with the official checkpoint is bound at 5.8-11.9 tok/s by PCIe | [W22][L2] |
| "The PRO 5000 and PRO 4000 have no role" (FreeToken path) | Still true for FreeToken and ds4. Layer-split engines (ik_llama.cpp) gain 30-45% from the PRO 5000 and 4-5% more from the PRO 4000 (estimate) | [L2] |
| "a layer split moves only one hidden-state vector per token" (workflow brief) | V4.1 hands over 4 streams (`hc_mult` 4): 40,976 B per token in vLLM's pipeline code; the cost is one hop of tens of microseconds, not bandwidth | [W1][L7 datacenter] |
| Local cache disk: 1.2 TB free, NVMe | 1.3 TB available on a Hyper-V virtual disk; no NVMe device is visible; 3.3-4.2 GB/s sequential | [L1] |

## Open questions

1. WSL2 pinned-memory ceiling on this host - decides A, X and E. Check: `cudaHostAlloc` in 256 MiB chunks until failure, as FreeToken PR #233 does [W7]
2. Expert hit share of FreeToken's cache with 4,188 slots on real prompts - decides whether A is near 23 or near 40 tok/s. Check: FreeToken `/v1/stats` or `ft ctl ... cache` during a decode run [L4]
3. ik_llama.cpp correctness on sm_120 with K-quant and IQ2 experts on CUDA - decides B and C. Check: perplexity of the same GGUF with experts on CUDA against experts on the CPU, as PR #2455 did [W8]
4. Random-read rate of the Hyper-V virtual disk for 10 MB expert reads and 4 KiB Engram rows - decides D and the Engram miss cost. Check: `fio` random read at 10 MiB and 4 KiB block sizes on `/home/lab/.cache`
5. Whether "keep CUDA work on it short" for the PRO 5000 permits a resident server holding 58-62 GiB on the display card
6. Whether the 40.5 tok/s Server Edition result holds on the 300 W Max-Q card at 91 °C (DEF-ENV-12)

## Sources

Web sources were read on 2026-10-16: [W1] by this step with `curl -sL --max-time 30 https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/config.json`, the others by the step-02 agents whose report is named.

- W1. DeepSeek-V4.1-Flash `config.json` - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/config.json
- W2. FreeToken PR #603 - https://github.com/FlashML-org/FreeToken/pull/603 (02-hybrid)
- W3. FreeToken issue #444 (275 GiB host RAM, janit's 0.75 and 0.88 ratios) - https://github.com/FlashML-org/FreeToken/issues/444 (02-hybrid)
- W4. FreeToken `docs/models.md` - https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/models.md (02-hybrid)
- W5. FreeToken `docs/cli.md` - https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/cli.md (02-hybrid)
- W6. FreeToken PR #460 branch document - https://raw.githubusercontent.com/ArqAlice/FreeToken/feat/deepseek-v4_1-flash/docs/deepseek-v41.md (02-hybrid)
- W7. FreeToken PR #233, WSL pin budget probe - https://github.com/FlashML-org/FreeToken/pull/233 (02-hybrid)
- W8. ik_llama.cpp PR #2455 - https://github.com/ikawrakow/ik_llama.cpp/pull/2455 (02-hybrid, 02-specialised)
- W9. ik_llama.cpp issue #2519 - https://github.com/ikawrakow/ik_llama.cpp/issues/2519 (02-hybrid, 02-specialised)
- W10. ik_llama.cpp issue #2683 - https://github.com/ikawrakow/ik_llama.cpp/issues/2683 (02-hybrid)
- W11. llama.cpp PR #28696 - https://github.com/ggml-org/llama.cpp/pull/28696 (02-hybrid, 02-checkpoints)
- W12. vcruz305 GGUF - https://huggingface.co/vcruz305/DeepSeek-V4.1-Flash-GGUF (02-checkpoints)
- W13. smalinin GGUF - https://huggingface.co/smalinin/DeepSeek-V4.1-Flash-GGUF (02-checkpoints)
- W14. DwarfStar model guide - https://github.com/antirez/ds4/blob/main/docs/MODELS.md (02-specialised)
- W15. DwarfStar source at `fc80bd6` - https://github.com/antirez/ds4/tree/fc80bd695da76ee14bcb86820bf900a5cdfda806 (02-specialised)
- W16. DwarfStar PR #1190 - https://github.com/antirez/ds4/pull/1190 (02-specialised)
- W17. DwarfStar PR #1180 - https://github.com/antirez/ds4/pull/1180 (02-specialised)
- W18. DwarfStar issue #847 - https://github.com/antirez/ds4/issues/847 (02-specialised)
- W19. DwarfStar issue #477, page-cache residency - https://github.com/antirez/ds4/issues/477 (02-specialised)
- W20. DwarfStar V4.1 GGUF sizes - https://huggingface.co/api/models/antirez/deepseek-v4.1-flash-gguf?blobs=true (02-specialised)
- W21. Lucebox KL table - https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-ROCMFP23-GGUF (02-checkpoints)
- W22. diffbot EXL3 3.0 bpw for 2x RTX PRO 6000 - https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000 (02-datacenter, 02-checkpoints)
- W23. AtomicChat KL protocol - https://huggingface.co/datasets/AtomicChat/DeepSeek-V4.1-Flash-NVFP4-metrics (02-checkpoints)
- W24. vLLM recipe - https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash (02-datacenter)
- W25. vLLM PR #60762 - https://github.com/vllm-project/vllm/pull/60762 (02-datacenter)
- W26. vLLM issue #56892 - https://github.com/vllm-project/vllm/issues/56892 (02-datacenter)
- W27. vLLM CUDA platform, WSL2 pinned memory - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/platforms/cuda.py (02-datacenter)
- W28. vLLM PR #56512 - https://github.com/vllm-project/vllm/pull/56512 (02-datacenter)
- W29. 05yuki KTransformers build - https://github.com/05yuki/dsv41-flash-dual-epyc (02-hybrid)
- W30. KTransformers issue #2213 - https://github.com/kvcache-ai/ktransformers/issues/2213 (02-hybrid)
- W31. JigSawPT report - https://github.com/JigSawPT/deepseek-v41-flash-on-5090 (02-specialised)
- W32. fastllm PR #727 - https://github.com/ztxz16/fastllm/pull/727 (02-hybrid)
- W33. LvLLM README - https://github.com/guqiong96/Lvllm (02-hybrid)
- W34. cortiq CMF - https://huggingface.co/infosave/DeepSeek-V4.1-Flash-cmf (02-specialised)
- W35. FreeToken roadmap issue #79 - https://github.com/FlashML-org/FreeToken/issues/79 (02-hybrid)
- W36. DeepSeek-V4.1-Flash model card - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash (prior note, 02-checkpoints)
- W37. Hugging Face model API for the official checkpoint - https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash?blobs=true (02-checkpoints)
- W38. NVIDIA RTX PRO 6000 Max-Q, 5000 and 4000 product pages - https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000-max-q/ , https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-5000/ , https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-4000/ (01-rig-survey)
- W39. tacos4me prune recipe - https://huggingface.co/tacos4me/DeepSeek-V4.1-Flash-Prune-2xRTX6K (02-specialised)
- W40. SGLang PR #39914 - https://github.com/sgl-project/sglang/pull/39914 (02-datacenter)
- W41. vLLM issue #59203, V4.1 on 8x RTX PRO 6000 Server Edition - https://github.com/vllm-project/vllm/issues/59203 (02-datacenter)

Local sources (paths relative to `/home/lab/workspace/learning/projects/gpu-benchmark`):

- L1. `reports/research/deepseek-v41/01-rig-survey.md` - VRAM, PCIe, host RAM, disk and pinned-memory measurements with their commands (`nvidia-smi --query-gpu=...`, `scratchpad/ram_bw.py`, `dd ... iflag=direct`, `scratchpad/pcie_bw.py`)
- L2. `logs/deepseek-v41-fit-estimate.log` - every estimate in this report, produced by `python3 -I - <<'EOF' ... EOF 2>&1 | tee logs/deepseek-v41-fit-estimate.log` (two runs; the second appends the term-by-term breakdown)
- L3. `docs/experiments/quantized-inference-experiments.md` E24-H81 and E24-H83 results - `sed -n 1442,1456p` and `sed -n 1483,1492p` on that file
- L4. `docs/recipes/r11-qwen38-flash-next-freetoken.md` - FreeToken startup on this host (121 s, expert banks 63.3 GiB in 53 s) - `sed -n 1,80p`
- L5. `docs/recipes/r13-qwen38-flash-next-strata.md` - Strata read experts at 1.52 GiB/s on this host - `sed -n 1,75p`
- L6. `docs/defects.md` DEF-ENV-12 - `grep -n -i "DEF-ENV-12" -A3 docs/defects.md`
- L7. Step-02 reports in `reports/research/deepseek-v41/`: hybrid = `02-hybrid-engines.md`, specialised = `02-specialised-engines.md`, datacenter = `02-datacenter-engines.md`, checkpoints = `02-checkpoints-quality.md`
- L8. Rounds E23-H74 (NCCL all-reduce floor 74 µs, busbw 25.8 GB/s) and E24-H85 (TP2 and EP2 at about 0.5x one card), as cited in `02-datacenter-engines.md` (its local source L5)

<!-- complete -->
