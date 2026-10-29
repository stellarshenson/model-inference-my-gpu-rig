# DeepSeek V4.1 Flash - downloadable checkpoints and their quality

Research step 02 of the DeepSeek V4.1 Flash workflow, dated 2026-10-16. It extends and corrects the 2026-09-15 note `references/[research] DeepSeek V4.1 Flash.md`. Every web source was read on 2026-10-16. Every local fact names the command that produced it.

Labels used on numbers:

- **[M-here]** - measured by this research on 2026-10-16 from Hugging Face API metadata or from safetensors and GGUF file headers read by HTTP range request (no tensor data downloaded except the byte samples named in the text)
- **[M-x]** - measured by publisher x, on the hardware named in the row
- **[C]** - claimed on a model card without a stated method
- **[E]** - estimated by this research, with the arithmetic shown

## Summary

- Hugging Face lists 242 repositories that match the model name on 2026-10-16 [M-here]. 60 are re-uploads with the official tensor-dtype counts, 62 are uncensored or abliterated derivatives, 24 are Apple MLX builds, about 55 carry distinct quantised, re-packed or pruned weights, and the remainder are copies of those, drafters, recipes, Engram-only packs and small or empty repositories
- unsloth, bartowski, ubergarm and lmstudio-community have published no V4.1 Flash checkpoint [M-here]. Their newest DeepSeek repositories are V4-Flash-Vision-Exp and V4-Pro-0813 (unsloth), V4-Flash-0731 (bartowski, lmstudio-community) and V3.2-Speciale (ubergarm). No AWQ or GPTQ-named checkpoint exists; the only GPTQ-packed variant is Intel's AutoRound W4A16 [M-here]
- The official checkpoint already stores routed experts as MXFP4 (268.95 GiB) and the Engram tables as FP8 (188.83 GiB) [M-here]. Every further size reduction therefore comes from the Engram tables (to about 97-103 GiB at 4 bits), from sub-4-bit experts (EXL3 2.7-3.5 bpw, GGUF 2-3 bit), or from expert pruning
- NVIDIA published `nvidia/DeepSeek-V4.1-Flash-NVFP4` on 2026-09-16 and switched its Engram tables to MXFP4 on 2026-10-14 (429.0 GB). Its Engram bytes equal the `LibertAIDAI` NVFP4 Engram bytes at every sampled position [M-here], and NVIDIA's six-benchmark evaluation of that checkpoint differs from the official one by −0.41 to +1.20 points with no consistent direction [M-NVIDIA, GB300, vLLM]. This answers open question 5 of the prior note for the Engram half
- Expert re-encodings MXFP4 → NVFP4 are value-lossless: the `LibertAIDAI` expert bytes equal the official bytes, and the NVIDIA bytes differ only by negative zero → positive zero (122,837 of 2,097,152 sampled nibbles, all `0x8 → 0x0`) [M-here]
- On the one shared KL protocol (AtomicChat, top-512, three corpora), the official checkpoint against itself scores 0.0160 KL on general text, NVFP4 0.0355, and the EXL3 3.0 bpw pack for two RTX PRO 6000 0.0545 [M-AtomicChat, 4×B200] [M-diffbot, 2× RTX PRO 6000 Max-Q]. The DwarfStar Q2 GGUF scores 0.260 KL and 78.3% top-1 on a different protocol [M-Lucebox]; cross-protocol comparison is indicative only
- The smallest non-Engram footprints are the 2-bit IQ2_XXS / Q2_K files (151.4-151.8 GiB: DwarfStar `ds41f-q2`, smalinin `IQ2_XXS_GU-Q2_K_Down`) and the EXL3 packs (183-208 GiB) [M-here]; the official non-Engram part is 286.41 GiB. The RTX PRO 6000 and RTX PRO 5000 have about 139.6 GiB free VRAM together while the other project's process holds 26 GiB, about 165.3 GiB without it [E]. Only the 2-bit files fit, only in the second case, and at the highest measured quality loss (KL 0.260); every other checkpoint needs expert offload or streaming on this workstation

## Method

Raw data sits in `logs/deepseek-v41-hfapi/` (gitignored). Scripts sit in `logs/deepseek-v41-hfapi-scripts/`.

| Step | Command | Output |
|---|---|---|
| Repository census | `curl -s "https://huggingface.co/api/models?search=<term>&limit=500"` for the terms `DeepSeek-V4.1-Flash`, `V4.1-Flash`, `deepseek-v4.1`, `V41-Flash`, `ds41f`, `dsv41`, `ds41`; `curl -s "https://huggingface.co/api/models?author=<a>&search=deepseek&sort=createdAt&direction=-1&limit=8"` for unsloth, bartowski, ubergarm, lmstudio-community, mradermacher | `search/*.json`, `repo-ids.txt` (242 ids) |
| File sizes, dates, dtype counts | `cat repo-ids.txt \| xargs -P 6 -I{} curl -s "https://huggingface.co/api/models/{}?blobs=true"` | `repos/*.json`, `summary.txt` |
| Model cards and configs | `curl -sL https://huggingface.co/<repo>/raw/main/README.md` and `.../config.json` | `readme/`, `config/` |
| Safetensors precision per component | `python3 -I st_headers.py <repo> logs/deepseek-v41-hfapi/repos logs/deepseek-v41-hfapi/headers` (reads the 8-byte length and the JSON header of every shard) | `headers/<repo>.txt`, `.groups.json`, `.tensors.json` |
| GGUF precision per component | `python3 -I gguf_headers.py <repo> logs/deepseek-v41-hfapi/repos <first-shard or .part1>` (parses GGUF metadata and tensor infos) | `headers/gguf__*.txt`, `headers/antirez_q2.gguf.txt`, `headers/antirez_q4.gguf.txt` |
| Byte identity of Engram tables and experts | `python3 -I tensor_sample.py <tensor> <shard> <bytes> <positions> <repo...>` (SHA-256 of 1 MiB samples at 4 evenly spaced offsets) and `python3 -I nibble_diff.py layers.20.ffn.experts.7.w2.weight model-00023-of-00048.safetensors 1048576 deepseek-ai/DeepSeek-V4.1-Flash nvidia/DeepSeek-V4.1-Flash-NVFP4` | `engram-sample-compare.txt` |
| Official repository history | `curl -s "https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash/commits/main"` and the paged `.../tree/main?expand=true` | `official-commits.json`, `official-tree-page*.json` |

Limits of the method:

- The tensor grouping uses name patterns (`experts.N` → routed, `shared_experts`/`shexp` → shared, `attn`/`indexer`/`compressor` → attention, `engram` → Engram, `mtp` → draft layers)
- Byte identity was checked on samples (4 × 1 MiB of a 49 GB table), not on whole tensors
- The GitHub API was rate-limited during this run, so pull-request states come from the rendered GitHub pages

## Corrections to the 2026-09-15 note

| Prior statement | Finding on 2026-10-16 | Source |
|---|---|---|
| Four checkpoint options (official, LibertAIDAI NVFP4, DwarfStar Q2, DwarfStar Q4) | 242 matching repositories; about 55 with distinct quantised, re-packed or pruned weights, including an NVIDIA NVFP4 release, Intel and AMD variants and EXL3 packs built for 2× RTX PRO 6000 | [M-here] census |
| FP4 Engram of the LibertAIDAI checkpoint is lossy and untested | NVIDIA's current Engram tables equal LibertAIDAI's at all sampled positions; NVIDIA measured −0.41 to +1.20 points on six benchmarks for NVFP4 experts with MXFP4 Engram | [M-here] `engram-sample-compare.txt`; [2] |
| Byte split inferred: about 296 GB FP4 experts, about 204 GB FP8 | Measured: routed experts 288.78 GB, draft-layer experts 7.22 GB (sum 296.0 GB), Engram tables 202.76 GB plus 0.31 GB Engram projections | [M-here] `headers/deepseek-ai_DeepSeek-V4.1-Flash.txt` |
| llama.cpp PR #28696 adds conversion only | The PR now carries conversion, runtime graph and chat template; still open, not merged; latest activity on the part of the page that was read: 2026-09-28 | [40] |
| DwarfStar `ds41f-q2` 341 GiB, `ds41f-q4` 483 GiB | Confirmed: 340.60 GiB and 482.97 GiB. Q4 re-quantises the MXFP4 experts to Q4_K (lossy, and 15.82 GiB larger than the MXFP4 source); both keep the native FP8 Engram rows | [M-here] `headers/antirez_q*.gguf.txt`; [21] |
| (Official README, not the prior note) "This release does not include a Jinja-format chat template" | `chat_template.jinja` added 2026-10-01 (PR #68); `inference/model.py` changed 2026-10-12 (indexer K-cache restore, PR #12); `encoding/` changed 2026-10-16. All 48 weight shards are unchanged since 2026-09-10 | [M-here] `official-tree-page*.json`, `official-commits.json` |

## Official checkpoint

`deepseek-ai/DeepSeek-V4.1-Flash`, created 2026-09-10 02:17 UTC, head commit `314113f8a7` (2026-10-16), MIT, not gated [1]. Repository total 510,313,372,827 bytes; tensor payload 510,286,023,000 bytes (475.24 GiB) in 48 shards and 96,085 tensors [M-here].

| Component | Format | Bytes | GiB |
|---|---|---:|---:|
| Routed experts, 40 layers × 384 | MXFP4: E2M1 packed 2 per byte (stored as I8) + UE8M0 scale per 32 | 288,777,830,400 | 268.95 |
| Engram tables, layers 1 and 14 (`engram.embed`) | FP8 E4M3 + UE8M0 scale per 1×32 row block | 202,758,032,400 | 188.83 |
| Draft layers (3 MTP / DSpark layers, 128 experts each) | MXFP4 experts, FP8 dense, BF16 heads | 7,932,874,632 | 7.39 |
| Attention (incl. indexer, compressor) | FP8 E4M3 + UE8M0 per 32×32 block; indexer `wk`, compressor and `weights_proj` BF16 | 5,230,613,728 | 4.87 |
| Embedding and output head | BF16 | 2,647,654,400 | 2.47 |
| Shared experts | FP8 E4M3 + UE8M0 per 32×32 block | 1,416,960,000 | 1.32 |
| Vision tower and aligner | BF16 | 970,536,960 | 0.90 |
| Router, mHC, norms, Engram projections | BF16 / F32 / FP8 | 551,520,480 | 0.51 |

Source: [M-here] `python3 -I st_headers.py deepseek-ai/DeepSeek-V4.1-Flash ...` → `headers/deepseek-ai_DeepSeek-V4.1-Flash.txt`. Non-Engram part: 307.53 GB (286.41 GiB).

### Official benchmark results (reference)

Published by DeepSeek on the model card [1]; [C] in the sense that the harness is internal. Instruct results use `reasoning_effort=100`, `temperature=1.0`, `top_p=0.95`.

| Instruct benchmark (metric) | V4.1 Flash | V4 Flash | V4 Pro |
|---|---:|---:|---:|
| GPQA Diamond (Pass@1) | 90.9 | 89.9 | 92.4 |
| HLE (Pass@1) | 36.8 (39.1 text-only) | 37.8 text-only | 42.7 text-only |
| Codeforces (rating) | 3471 | 3289 | 3348 |
| MathArena Apex (Pass@1) | 65.6 | 58.6 | 65.3 |
| Terminal-Bench 2.1 (Pass@1) | 90.6 | 82.7 | 87.9 |
| Terminal-Bench 3.0 (Pass@1) | 30.0 | 7.6 | 11.8 |
| Terminal-Bench 4.0 (Pass@1) | 31.2 | 7.0 | 12.4 |
| DeepSWE v1.1 (resolved) | 74.2 | 54.4 | 62.7 |
| ProgramBench (Almost@1) | 20.3 | - | 15.5 |
| NL2Repo-Bench (score) | 64.0 | 54.2 | 61.5 |
| CyberGym (Pass@1) | 88.1 | 76.7 | 83.3 |
| SEC-Bench Pro (Pass@1) | 62.8 | 30.9 | 56.4 |
| ExploitGym (Pass@1) | 15.3 | 1.8 | 5.4 |
| HLE with tools (Pass@1) | 63.9 | 51.5 | 60.0 |
| AutomationBench (Pass@1) | 54.8 | 37.7 | 43.2 |
| Agent's Last Exam (Pass@1) | 31.8 | 25.2 | 25.7 |
| Chartography with tools (Pass@1) | 78.9 | - | - |
| BabyVision with tools (Pass@1) | 89.6 | - | - |
| ZeroBench-main with tools (Pass@5) | 49.0 | - | - |

| Base benchmark (metric, shots) | V4.1 Flash Base | Base benchmark (metric, shots) | V4.1 Flash Base |
|---|---:|---|---:|
| AGIEval (EM, 3-5) | 83.4 | BigCodeBench (Pass@1, 3) | 60.6 |
| MMLU-Pro (EM, 5) | 74.1 | HumanEval (Pass@1, 0) | 79.4 |
| C-Eval (EM, 5) | 92.1 | GSM8K (EM, 8) | 93.0 |
| MultiLoKo (judge, 5) | 45.5 | MATH (EM, 4) | 61.1 |
| SimpleQA-Verified (EM, 25) | 42.3 | MGSM (EM, 8) | 80.2 |
| SuperGPQA (EM, 5) | 53.1 | LongBench-V2 (EM, 1) | 45.2 |
| BBH (EM, 3) | 86.1 | MMMU-Pro (EM, 4) | 56.5 |
| BBEH (EM, 1) | 27.2 | CVBench (EM, 4) | 77.9 |
| DROP (F1, 1) | 87.9 | DocVQA (judge, 4) | 95.6 |
| HellaSwag (EM, 0) | 87.2 | RefCOCO-avg (Acc@0.5, 0) | 86.0 |

### The official checkpoint as measured by third parties

These are the baselines that the quantisation comparisons below use. They differ from DeepSeek's numbers because harness, shots and reasoning settings differ.

| Measured by | Hardware and engine | Benchmark | Official checkpoint score | Source |
|---|---|---|---:|---|
| NVIDIA | GB300, vLLM, `reasoning_effort=100` | GPQA Diamond / AA-LCR / SciCode / IFBench / MMMU-Pro / Terminal-Bench 2.1 | 91.035 / 78.563 / 54.401 / 76.667 / 74.046 / 81.60 | [2] |
| Intel (`intel-ai`) | 4× B300, vLLM 0.29.1rc1.dev471, lm-eval 0.4.13, TP2 | GSM8K 5-shot / MMLU / PIQA acc_norm / HellaSwag acc_norm | 0.9553 / 0.8886 / 0.8613 / 0.8713 | [8] |
| AMD | MI355/MI350, vLLM ROCm | GSM8K 8-shot / GPQA Diamond 0-shot thinking | 92.87 and 92.95 (two cards) / 89.39 | [9], [10] |
| Intel (`lvkaokao`) | 4× H200, vLLM main | GSM8K raw 5-shot, thinking off, n=1319 | 92.87 | [11] |
| `msuiche` | 8× H200, vLLM image `deepseekv41-flash-0909` | MMLU (10 per subject) / HellaSwag / NIAH 32K | 85.1 / 71.5 / 0.600 | [6] |
| AtomicChat | 4× B200, vLLM PR #56214 branch | Perplexity neutral / code / agentic | 2.9685 / 1.8919 / 1.3861 | [4] |
| `sudoingx` | 2× DGX Spark, vLLM | HumanEval+ / MBPP+ / IFEval prompt strict | 97.6 and 92.1 / 91.0 and 77.5 / 89.5 | [27] |

## Repository census

| Category | Repositories | Notes |
|---|---:|---|
| Official | 1 | `deepseek-ai/DeepSeek-V4.1-Flash` |
| Re-uploads with the official dtype counts | 60 | e.g. `RedHatAI/DeepSeek-V4.1-Flash` (header byte-identical to the official [M-here]); two of them (`AxonZeta/...-AZ-Focus`, `oakmindai/...-FTW`) describe themselves as fine-tunes |
| Uncensored, abliterated, heretic | 62 | Behaviour-modified weights; excluded from the quality analysis |
| Apple MLX (Metal only) | 24 | Do not load on CUDA engines; listed in the last catalogue table |
| Quantised, re-packed, pruned, drafters, Engram-only packs, recipes | about 95 | Catalogued below where they carry model weights |

Source: [M-here] `summary.txt`, classification by name and dtype counts.

## Checkpoint catalogue

Upload date is the Hugging Face `createdAt`; a later `lastModified` is given where the weights changed. Size is the repository total from the API. Precision columns come from the header read [M-here] unless marked otherwise.

### Safetensors checkpoints in the official layout family

| Repository | Uploaded | Size | Routed experts | Shared experts | Attention | Engram tables | Engines named by the publisher |
|---|---|---:|---|---|---|---|---|
| `deepseek-ai/DeepSeek-V4.1-Flash` | 2026-09-10 | 510.3 GB | MXFP4 (268.95 GiB) | FP8 32×32 | FP8 32×32 | FP8 + UE8M0/32 (188.83 GiB) | vLLM (PR #56214, merged 2026-09-10), SGLang `dev-dsv41`, DeepSeek `inference/` |
| `nvidia/DeepSeek-V4.1-Flash-NVFP4` | 2026-09-16, Engram changed 2026-10-14 | 429.0 GB | NVFP4 W4A4, value-lossless cast, calibrated `input_scale` (284.77 GiB) | FP8 | FP8 | MXFP4 (97.28 GiB); revision `3431dde3` keeps FP8 and is 527.3 GB | vLLM with PR #61530 (open) for the current revision; vLLM image `deepseekv41-flash-0909` and SGLang `dev-cu13-dsv41` for `3431dde3` [2] |
| `LibertAIDAI/DeepSeek-V4.1-Flash-NVFP4` | 2026-09-10 | 429.4 GB | NVFP4 weight-only, value-lossless (284.77 GiB); draft experts also NVFP4 | FP8 | FP8 | FP4 E2M1 + UE8M0/32 (97.28 GiB), bytes equal to NVIDIA's at all samples | FreeToken PR #460 (prior note); publisher names no engine [3] |
| `s-zaizen/DeepSeek-V4.1-Flash-NVFP4` | 2026-09-10 | 527.3 GB | NVFP4 cast, `input_scale` 1.0; expert bytes equal NVIDIA's at samples | FP8 | FP8 | FP8 (unchanged) | none claimed [5] |
| `AtomicChat/DeepSeek-V4.1-Flash-NVFP4-nvidia` | 2026-09-10 | 527.3 GB | NVFP4, NVIDIA recipe, calibrated | FP8 | FP8 | FP8 | vLLM PR #56214 branch, 4× B200 [4] |
| `TechnoBaptist/...-NVFP4`, `AxionML/...-NVFP4` | 2026-09-17, 2026-09-29 | 527.3 GB each | Copies of NVIDIA revision `3431dde3` (AxionML states this; TechnoBaptist reuses NVIDIA's card text) | FP8 | FP8 | FP8 | as NVIDIA `3431dde3` |
| `msuiche/DeepSeek-V4.1-Flash-NVFP4` | 2026-09-10 | 414.9 GB | MXFP4 (unchanged) | NVFP4 weight-only | NVFP4 weight-only | NVFP4 (103.00 GiB) | none can load it as-is (card, 2026-09-16) [6] |
| `aidendle94/DeepSeek-V4.1-Flash-NVFP4-Engram` | 2026-09-16 | 418.1 GB | MXFP4 | FP8 | FP8 | NVFP4 with GPTQ error feedback and MSE scale (103.00 GiB) | publisher's vLLM stack on 4× DGX Spark [7] |
| `intel-ai/DeepSeek-V4.1-Flash-MXFP4-Mixed-CT-AutoRound` | 2026-09-30 | 510.5 GB | MXFP4, bytes identical to official (publisher checked all 143,317 tensors), run as W4A4 | MXFP8 (same bytes) | MXFP8 (same bytes) | FP8 (identical) | vLLM 0.29.1rc1 with two patches [8] |
| `amd/DeepSeek-V4.1-Flash-Quark-MXFP4` | 2026-09-14 | 509.6 GB | OCP MXFP4 W4A4 | MXFP4 | FP8, unchanged (the card text says MXFP8, but its exclude list holds `*attn*` and the scale bytes equal the official ones) | FP8 | vLLM ROCm image, MI350/MI355 [9] |
| `amd/DeepSeek-V4.1-Flash-Quark-PTPC-FP8` | 2026-09-20 | 769.0 GB | FP8 per-channel (506.25 GiB) | PTPC-FP8 | PTPC-FP8 | PTPC-FP8 (185.97 GiB) | vLLM ROCm nightly + PRs #57760, #57071 [10] |
| `lvkaokao/...-W4A16-Engram-AutoRound` (and identical-size `INCModel3/...`) | 2026-09-14 / 2026-09-15 | 451.7 GB | INT4 g32 symmetric, GPTQ packing, RTN (261.04 GiB + 31.64 GiB scales) | BF16 (dequantised) | BF16 (dequantised) | INT4 g32 + FP16 scale (103.00 GiB) | vLLM main ≥ PR #56201 + out-of-tree `dsv41-quant-plugin`, experts on MoeWNA16/Marlin [11] |
| `lvkaokao/...-MXFP4-Engram-AutoRound` | 2026-09-14 | 412.0 GB | MXFP4 (official bytes) | FP8 | FP8 | MXFP4 (97.28 GiB), bytes differ from NVIDIA's | vLLM main + plugin, `DSV41_ENGRAM_DTYPE=fp4` [12] |
| `INCModel3/...-MXFP4-Engram-AutoRound` | 2026-09-15 | 412.2 GB | MXFP4 (official bytes) | MXFP8 1×32 relayout | MXFP8 1×32 relayout | MXFP4, bytes equal `lvkaokao`'s at samples | vLLM main ≥ PR #56201 [13] |
| `caiovicentino1/...-HLWQ-Engram-Q4` / `-Q5` | 2026-09-10 | 408.9 / 433.5 GB | MXFP4 (official bytes) | FP8 | FP8 | HLWQ 4-bit / 5-bit: Hadamard rotation + Lloyd-Max codebook (about 101 / 126 GB [E]: repository total − 307.5 GB non-Engram) | SGLang `dev-dsv41` pinned digest + adapter + SM120 prefill patch, 4× RTX PRO 6000 [14] |
| `yijuchen/...-FP4PTPC`, `ginsongsong/...-FP4PTPC` | 2026-09-28, 2026-10-12 | 510.3 GB | MXFP4 | FP8 per-channel | FP8 per-channel | FP8 | AMD gfx942 SGLang/AITER [15] |
| `yijuchen/...-FP8-PTPC`, `timur136/...-FP8` | 2026-09-28 | 772.1 / 772.0 GB | FP8 (dequantised from MXFP4) | FP8 | FP8 | FP8 | not stated |
| `PrimeIntellect/DeepSeek-V4.1-Flash-bf16` | 2026-10-15 | 1,336.0 GB | BF16, exact dequantisation | BF16 | BF16 | FP8 (kept) | vLLM online FP8, prime-rl training [16] |
| `local-inference-lab/...-lossless-CSF` | 2026-10-04 | 495.7 GB | MXFP4 with losslessly compressed scale planes | FP8 | FP8 | FP8 | publisher's own container; no `model.safetensors.index.json`; licence LIL-1.0, not MIT [17] |
| `Avdpro/DeepSeek-V4.1-Flash-SSD` | 2026-09-14 | 510.3 GB | official values, experts externalised to `experts/` | FP8 | FP8 | FP8 | AI2Apps runtime only [C] |
| `xwu-intel/...-7layers-compact-engram` | 2026-09-29 | 63.5 GB | 7-layer test truncation (47.07 GiB experts) | - | - | reduced | test artefact, not the full model |

### GGUF checkpoints

No upstream llama.cpp release loads any of these files on 2026-10-16: PR #28696 is open [40]. Each file needs the fork its publisher names. "Native FP8 rows" means the official E4M3 bytes and E8M0 scales copied unchanged.

| Repository and file | Uploaded | Size | Routed experts | Shared / attention | Engram tables | Engine | Quality evidence |
|---|---|---:|---|---|---|---|---|
| `antirez/deepseek-v4.1-flash-gguf` `ds41f-q2` | 2026-09-11 | 365.71 GB (340.60 GiB) | IQ2_XXS gate/up + Q2_K down (142.38 GiB), 8,192-token imatrix | Q8_0 / Q8_0 | native FP8 rows (188.83 GiB) | DwarfStar: Metal text and vision; CUDA text on DGX Spark; no DSpark, no pipeline execution [21], [41] | KL 0.260, top-1 78.3%, perplexity 9.71 against 8.45 [M-Lucebox] |
| same repository, `ds41f-q4` | 2026-09-11 | 518.60 GB (482.97 GiB), two parts | Q4_K (284.77 GiB), re-quantised from MXFP4 | Q8_0 / Q8_0 | native FP8 rows | DwarfStar | "small probability-score loss" in batched prefill, no numbers [41] |
| `dongnhdev/...-Q2-EngramQ4-GGUF` | 2026-10-02 | 267.41 GB (249.04 GiB), six parts | as `ds41f-q2` (byte-identical outside Engram) | Q8_0 / Q8_0 | `lloyd4_e5m3_32_r136` 4-bit codebook (97.28 GiB) | `dongnh311/ds4-metal-qwen` fork (Metal); upstream DwarfStar refuses it [22] | NLL −0.05% (general), +0.94% (long) against `ds41f-q2` [M-dongnhdev] |
| `buddalaw/...-K160-Q2-GGUF`, `-K128-Q2-GGUF` | 2026-10-11 | 365.71 GB each | as `ds41f-q2`, with on average 160 (or 128) of 384 experts per layer disabled in the router | Q8_0 / Q8_0 | native FP8 rows | DwarfStar, CUDA or Metal [23] | Italian legal domain only: mean KL 0.098, top-1 92.5% [M-buddalaw] |
| `kernelpool/DeepSeek-V4.1-Flash-MXFP4-GGUF` | 2026-09-17 | 501.6 GB main + 7.97 GB drafter | MXFP4 (268.95 GiB) | Q8_0 / Q8_0 | native FP8 rows | DwarfStar-format metadata (`e4m3_e8m0_32_row264`); no card | none |
| `JigSawPT/DeepSeek-V4.1-Flash-GGUF` | 2026-09-11, changed 2026-09-23 | 501.81 GB (467.34 GiB), 11 shards | MXFP4, lossless repack (480/480 blocks checked) | Q8_0 / Q8_0 | native FP8 rows | `JigSawPT/llama.cpp` branch `dsv41-porte`, text only; RTX 5090 + 125.7 GiB RAM: 5.1 tok/s new content, 21.4 tok/s resident [24] | logit correlation 0.9967 against the reference at 1,401 tokens [M-JigSawPT] |
| `smalinin/DeepSeek-V4.1-Flash-GGUF` MXFP4 | 2026-09-12 | 507.95 GB | MXFP4 | Q8_0 / Q8_0 | Q8_0 (194.56 GiB) | `smalinin/llama.cpp` branch `my_build_deepseek41`, CUDA only, vision mmproj [25] | none |
| smalinin Q2_K_Protected | 2026-09-12 | 413.39 GB | Q2_K gate/up + Q3_K down (183.25 GiB), 262,144-token imatrix | Q5_K-Q6_K / Q6_K | Q8_0 | same | none (tg32 35.70 tok/s on six GPUs [M-smalinin]) |
| smalinin IQ3_XS | 2026-09-12 | 434.02 GB | IQ3_S / IQ3_XXS (205.66 GiB) | IQ3 / IQ3_S | Q8_0 | same | none |
| smalinin IQ2_XXS_GU-Q2_K_Down | 2026-09-12 | 371.44 GB | IQ2_XXS / Q2_K (142.38 GiB) | Q8_0 / Q8_0 | Q8_0 | same | none |
| smalinin Q2_K-Q5 | 2026-09-12 | 335.38 GB | Q2_K / Q3_K (183.25 GiB) | Q2_K-Q3_K / Q2_K | Q5_K (125.89 GiB) | same | none |
| `vcruz305/DeepSeek-V4.1-Flash-GGUF` Q2_K / Q3_K_M / Q4_K_M | 2026-09-10 | 264.52 / 347.27 / 444.74 GB | Q2_K-Q3_K / Q3_K-Q5_K / Q4_K-Q6_K | same type as experts | Q2_K / Q3_K / Q4_K (60.18 / 78.81 / 103.16 GiB) | `vcruz305/llama.cpp` branch `runtime/deepseek41`, sparse attention unfinished per card [26] | Q1_0 withdrawn: one repeated token for every prompt [26] |
| vcruz305 file labelled `Q8_0` | 2026-09-10 | 507.95 GB | MXFP4 (file type 38); shards 8-10 byte-identical to smalinin MXFP4 | Q8_0 | Q8_0 | as above | none |
| `Solstice-AI/...-GGUF`, `AMAImedia/...-FP8-GGUF` (`GGUF/`) | 2026-09-12, 2026-09-10 | copies | Byte copies of vcruz305 files (equal LFS SHA-256) [M-here] | | | | |
| `mxxm-t/DeepSeek-V4.1-Flash-GGUF` | 2026-09-11 | 403.50 GB + 7.97 GB drafter | MXFP4 repack | Q8_0 / Q8_0 | MXFP4 (97.28 GiB) | `mx-llama.cpp` fork, CUDA and ROCm images, layer and tensor parallel, text only [28] | structural checks only |
| `apetersson/...-MixedQ2-GGUF` | 2026-09-10 | 168.93 GB | IQ2_XXS / Q2_K (142.38 GiB), no imatrix | BF16 / BF16 | not included | no runtime shown end to end; SGLang GGUF path needs a mapper patch [29] | weight cosine min 0.9407 (IQ2_XXS), 0.9633 (Q2_K) against MXFP4 [M-apetersson, CPU] |
| `pfeifferj/...-GSQ-RCO-GGUF` | 2026-09-13 | 415.76 GB + 9.32 GB drafter + mmproj | GSQ grid in Q2_K / Q3_K containers (184.11 GiB), 3.0 bpw backbone | Q8_0 / Q8_0 | Q8_0 (194.56 GiB) | publisher's runtime build [30] | MMLU-Pro 61.00% (2,000-question subset, no reasoning), perplexity 3.4846; no official baseline on the same protocol [M-pfeifferj] |
| `Lucebox/...-ROCMFP23-GGUF` (5 files) | 2026-09-17 | 355-405 GB | custom ggml types 104/107 or IQ2/IQ3 | Q8_0 or MXFP8 (type 117) | native FP8 rows | Lucebox engine, AMD R9700 and Strix Halo only [31] | see the KL table |
| `SaturnHeaven/...-RANMA-Engram-GGUF` | 2026-10-13 | 202.76 GB | - | - | official FP8 values as MXFP8 (Engram only) | `ranma.cpp` fork (RDNA4 target) [32] | lossless by construction |

Drafter-only GGUF files (no main model): `JigSawPT/...-DSpark-GGUF` (7.97 GB, same bytes as smalinin's drafter), `Lucebox/...-DSpark-GGUF`, `pokey2025/...-ik-llama-GGUF` (drafter and mmproj for ik_llama.cpp; ik_llama.cpp merged its `deepseek41` vision PR #2545 on 2026-09-28 [42]).

### EXL3 checkpoints

EXL3 packs re-encode the routed experts with exllamav3 trellis quantisation. None loads in stock vLLM or stock exllamav3; each needs the publisher's vLLM plugin or engine.

| Repository | Uploaded | Size | Routed experts | Other components | Engram tables | Engine | Quality evidence |
|---|---|---:|---|---|---|---|---|
| `coolbho3k/DeepSeek-V4.1-Flash-EXL3-3bpw` | 2026-09-14, refit 2026-09-27 | 635.9 GB (215.4 model + 202.8 FP8 Engram + 209.7 paged Engram copy + 7.9 draft) | EXL3 3.0 bpw MUL1, calibrated (189.84 GiB) | official FP8 / BF16 | native FP8 | patched vLLM + ExLlamaV3 on 2× DGX Spark [33] | KL 0.04137, top-1 93.633%, perplexity 3.81740 against 3.79768 [M-coolbho3k] |
| `diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000` | 2026-09-11, 3.0 pack since 2026-09-30, rebased 2026-10-15 | 332.1 GB | coolbho3k's 3.0 bpw experts | official FP8; draft experts EXL3 3-bit | INT4 + FP16 scale per 32 (103.00 GiB) | vLLM nightly `5555a2d8` + recipe patches, TP2 on 2× RTX PRO 6000 Max-Q (sm_120, PCIe, no NVLink) [34] | AtomicChat-protocol KL 0.0545 / 0.0321 / 0.0101; GSM8K-200 98.0%, HumanEval 95.7% [M-diffbot] |
| `Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw` / `-3.0bpw` | 2026-09-12 | 210.7 / 219.3 GB | EXL3 2/3-bit mix (181.93 GiB at 2.9) | attention and shared EXL3 4-6 bpw, head 6 bpw, draft 4 bpw | not included (use official shards 47-48) | vLLM with EXL3 support [35] | measured by others: KL 0.0295 [M-sudoingx], 0.0594 [M-jayleaton], 0.248 agentic [M-Krishando] |
| `sudoingx/DeepSeek-V4.1-Flash-EXL3-2.7bpw` | 2026-10-12 | 196.3 GB | EXL3 K2-K5 per expert, 2.70 bpw (170.86 GiB) | dense EXL3 K4-K5 | not included | vLLM main `6e517b15` + patches + `vllm_exl3_moe` plugin, 2× DGX Spark [27] | KL 0.0243, top-1 95.57%, perplexity 1.5167 against 1.4978 [M-sudoingx] |
| `manateelazycat/...-Thor-EXL3-2.7bpw` | 2026-10-14 | 399.4 GB | same card text as sudoingx; includes the Engram shards | | native FP8 | as sudoingx | as sudoingx |
| `Krishando/DeepSeek-V4.1-Flash-EXL3-2.86bpw` | 2026-10-09 | 213.8 GB | EXL3 2-5 bpw, Hessian-traced (181.00 GiB) | official FP8 | not included | TensorFold, 2× DGX Spark [36] | KL 0.168 agentic, 0.088 general; MMLU 88.0%; GSM8K 97/100 [M-Krishando] |
| `jayleaton/DeepSeek-V4.1-Flash-EXL3-2.8bpw` | 2026-10-09 | 203.8 GB | EXL3 2-5 bpw, 2.78 bpw stored | shared 5.9, attention 4.02 bpw | not included | TensorFold Zig engine, 2× DGX Spark [37] | KL 0.0469 against Mia 2.9's 0.0594; MMLU-200 88.5% [M-jayleaton] |
| `jeet0733/DeepSeek-V4.1-Flash-EXL3-C4h36` | 2026-09-17 | 210.6 GB | Mia 2.9 budget re-split K2/K3/K4 by routing usage | as Mia | not included | publisher's mixed-K branch, 2× DGX Spark | WikiText-2 perplexity +2.46% against native (Mia base pack +4.05%) [M-jeet0733] |
| `0xSero/DeepSeek-V4.1-Flash-Spark` | 2026-10-03 | 461.9 GB | EXL3 K2/K3/K5, 2.77 bpw | official | native FP8 | companion vLLM image, 2× DGX Spark | KL 0.0327 [M-sudoingx panel] |
| `bot-lab-21/...-EXL3-3.5bpw-Pollard` | 2026-09-11 | 460.1 GB | EXL3 K3/K4, 3.51 bpw | official | native FP8 | vLLM + cuda-exl3 plugin, 4× DGX Spark | KL 0.057 [M-drowzeys protocol] |
| `drowzeys/DeepSeek-V4.1-Flash-TR3-Hybrid` | 2026-09-12 | 440.1 GB | EXL3 K3 tail + 64 MXFP4 experts per layer (about 3.22 bpw) | official | native FP8 | vLLM TP4, 4× DGX Spark | KL 0.032, top-1 0.984 [M-drowzeys] |
| `wrldsuksgo2mars/DeepSeek-V4.1-EXL3-K3.25-v1` / `-FP4PLE-v1` | 2026-09-15 | 441.4 / 349.2 GB | EXL3 K3/K4, 3.25 bpw | official | FP8 / NVFP4 (103.00 GiB) | none; "behavioral quality unvalidated" [38] | none |
| `SaturnHeaven/...-EXL3-3.0bpw-RANMA-EXL3-GGUF` | 2026-10-13 | 218.4 GB | Mia 3.0 bpw experts in a GGUF container | | separate repository | `ranma.cpp` [32] | none |

### Expert-pruned checkpoints

| Repository | Uploaded | Size | Experts kept per layer | Precision | Engine | Quality evidence |
|---|---|---:|---|---|---|---|
| `LibertAIDAI/DeepSeek-V4.1-Flash-REAP-272E` | 2026-09-11 | 223.0 GB, shards 1-46 only (Engram shards come from the official repository) | 272 of 384, text + image saliency | official MXFP4 / FP8 | does not load in vLLM (272 is not in the fused-router expert table) [18] | text perplexity 3.8060 against 3.6552 (+4.13%); caption perplexity +1.9% [M-LibertAIDAI] |
| `LibertAIDAI/DeepSeek-V4.1-Flash-REAP-256E` | 2026-09-11 | 210.9 GB, shards 1-46 only | 256 of 384, modality-balanced ranking | official | vLLM on 2× GB10 (sm_121), `--enforce-eager`, patched FlashInfer sparse-MLA [19] | text perplexity 4.1723 (+14.14%); caption perplexity +8.9% [M-LibertAIDAI] |
| `tacos4me/DeepSeek-V4.1-Flash-Prune-2xRTX6K` | 2026-09-12 | recipe only (keep sets, patches); weights come from the official repository | 224 of 384, routing frequency over a four-corpus mix | official MXFP4 | SGLang dsv4.1 branch + 20 commits, TP2 on 2× RTX PRO 6000 (sm_120, PCIe) [20] | GPQA Diamond 184/198 = 92.9%; GSM8K 198/200; text-profiled keep set: GPQA 67.7% (chemistry 45.2%) [M-tacos4me] |
| `sayyidfareed/...-Next-DGX-Spark-512K` | 2026-09-13 | 310.6 GB | 154 of 384, CB3 expert pack | custom | publisher's single-Spark runtime | none against official |
| `pipenetwork/...-REAP25-MLX` / `-REAP50-MLX` | 2026-09-10 | 351.1 / 274.7 GB | 288 / 192 of 384 | MLX 4-bit experts, 8-bit dense and Engram | MLX (Apple) | WikiText-2 perplexity ratio ×1.0281 / ×1.1681 against the unpruned MLX build [M-pipenetwork] |
| `rapid-mlx/...-REAP-2bit-MLX` | 2026-09-10 | 212.9 GB | 336 of 384 | MLX 2-bit | Rapid-MLX 0.14.1 (Apple) | qualification checks only |
| `buddalaw/...-K160-Q2-GGUF` | 2026-10-11 | 365.71 GB | 160 of 384 active on average (router-disabled, weights kept) | DwarfStar Q2 | DwarfStar | domain-specific; see GGUF table |

LibertAIDAI's own card for the NVFP4 checkpoint argues that calibration-free pruning finds no cold experts (router-bias standard deviation 0.0627) and that `gate.bias` and `gate.bias_vl` correlate at −0.05, so text-only calibration damages the vision path [3]. Its REAP cards and the tacos4me GPQA result both show the same effect: the calibration corpus decides which capabilities survive.

### Other formats

| Repository | Uploaded | Size | Content | Engine |
|---|---|---:|---|---|
| `helenk/DeepSeek-V4.1-Flash-WARP` | 2026-09-19 | 320.0 GB | per-layer expert `.bin` files (5.10 GB each) and Engram row parts; no card | unknown |
| `drawthingsai/DeepSeek-V4.1-Flash` | 2026-09-20 | 364.2 GB | `i2x` checkpoint 161.4 GB + Engram 202.8 GB | Draw Things (Apple) |
| `meshapplied/DeepSeek-V4.1-Flash-Ternary-Latest` | 2026-10-08 | 141.3 GB | ternary routed-expert overlay, `ternary-g128-hadamard-gptq`; base weights not included | `meshapplied/goethe`, 4 GPUs |
| `infosave/DeepSeek-V4.1-Flash-cmf` | 2026-09-10 | 499.1 GB | `cortiq` format | cortiq |
| 24 MLX repositories, for example `mlx-community/...-MLX-4bit` (552.9 GB), `pipenetwork/...-MLX-mixed-4_8bit` (427.6 GB), `Jundot/...-oQ4e-mtp` (432.0 GB), `inferencerlabs/DeepSeek-V4.1-MLX-Q4i` (467.0 GB) | 2026-09-10 to 2026-10-12 | 4.5-553 GB | Apple MLX quantisations | MLX on Apple silicon only |

## Engram table encodings

The Engram tables are 40% of the official checkpoint and the main lever for size. All working V4.1 stacks keep them in host RAM or read them from disk; 48 rows are gathered per token.

| Encoding | Bits per value incl. scales | Both tables | Checkpoints | Table-level error | End-to-end evidence |
|---|---:|---:|---|---|---|
| FP8 E4M3 + UE8M0/32 (official) | 8.25 | 202.76 GB (188.83 GiB) | official, DwarfStar files, JigSawPT, kernelpool, coolbho3k | - | reference |
| PTPC-FP8 (AMD) | 8 + FP32 row scale | 199.7 GB | `amd/...-PTPC-FP8` | not stated | GSM8K 92.95 = official 92.95 [M-AMD] |
| GGUF Q8_0 | 8.5 | 208.90 GB (194.56 GiB) | smalinin (4 variants), vcruz305 `Q8_0`, pfeifferj | not stated | none |
| GGUF Q5_K | 5.5 | 135.17 GB | smalinin Q2_K-Q5 | not stated | none |
| HLWQ 5-bit | about 5.1 [E] | about 126 GB [E] | caiovicentino1 Q5 | half the Q4 error [C] | none separate |
| NVFP4 (E2M1 + E4M3/16 + FP32) | 4.5 | 110.6 GB (103.00 GiB) | aidendle94, msuiche, wrldsuksgo2mars FP4PLE | 8.99% / 9.06% relative RMS (aidendle94), 9.4% (msuiche) | teacher-forced mean logprob −0.111 against −0.112, argmax agreement 97.5% both; needles at 32K and 128K found [M-aidendle94, 4× DGX Spark] |
| INT4 g32 + FP16 scale | 4.5 | 110.6 GB (103.00 GiB) | lvkaokao / INCModel3 W4A16, diffbot (different bytes) | not stated | only whole-checkpoint results (W4A16 GSM8K; diffbot KL) |
| MXFP4 (E2M1 + UE8M0/32) | 4.25 | 104.45 GB (97.28 GiB) | nvidia (current), LibertAIDAI (equal bytes at samples), mxxm-t GGUF; lvkaokao / INCModel3 (different bytes) | about 12% relative L2 (NVIDIA); mean cosine 0.9934 (LibertAIDAI); about 0.12 relative error (lvkaokao) | six benchmarks, −0.41 to +1.20 points [M-NVIDIA]; GSM8K 0.967 against 0.966 [M-vLLM PR #61530]; GSM8K 92.19/92.27 against 92.87 [M-lvkaokao] |
| `lloyd4_e5m3_32_r136` (DwarfStar fork) | 4.25 | 104.45 GB (97.28 GiB) | dongnhdev | not stated | NLL −0.05% general, +0.94% long, within the noise of 5- and 6-bit controls [M-dongnhdev] |
| HLWQ 4-bit (Hadamard + Lloyd-Max) | 4.125 | about 101 GB | caiovicentino1 Q4 | 9.67% relative RMSE, cosine 0.99536 | teacher-forced NLL prose 0.0601 against 0.0668, code 0.1233 against 0.1086, needles 0.1228 against 0.0840; 5/5 needles to 52K [M-caiovicentino1, 4× RTX PRO 6000] |
| GGUF Q4_K / Q3_K / Q2_K | 4.5 / 3.44 / 2.63 | 110.77 / 84.62 / 64.62 GB (tables + projections) | vcruz305 ladder | not stated | none |
| MLX 8 / 6 / 4-bit | - | - | pipenetwork | 6-bit equal to FP8 in free-running divergence (0.1945 against 0.1948); 4-bit +7.3% | per-layer divergence only [M-pipenetwork] |

Byte identity of the 4-bit MXFP4 tables [M-here]:

- `layers.1.engram.embed.weight` (49,152,789,504 bytes): SHA-256 of four 1 MiB samples at evenly spaced offsets is equal for `nvidia` and `LibertAIDAI` (`47c2ce2f…`, `26f16b02…`, `5f099336…`, `b9431f5c…`), and equal for `lvkaokao` and `INCModel3` (`ac7a9fbb…`, …); the two pairs differ from each other
- `layers.1.engram.embed.scale` (3,072,049,344 bytes): four 256 KiB samples equal for `nvidia` and `LibertAIDAI`; the official FP8 scales differ from both, as expected for recomputed scales
- The diffbot INT4 table and the Intel W4A16 INT4 table share a layout but differ in bytes

## Quality evidence

### Benchmarks against the official checkpoint on the same harness

| Variant | Measured by, hardware | Benchmark | Official | Variant | Difference |
|---|---|---|---:|---:|---:|
| nvidia NVFP4 + MXFP4 Engram | NVIDIA, GB300, vLLM | GPQA Diamond (16 repeats) | 91.035 | 90.783 | −0.25 |
| | | AA-LCR (16 repeats) | 78.563 | 79.562 | +1.00 |
| | | SciCode | 54.401 | 53.994 | −0.41 |
| | | IFBench (5 repeats) | 76.667 | 77.867 | +1.20 |
| | | MMMU-Pro | 74.046 | 74.566 | +0.52 |
| | | Terminal-Bench 2.1 (8 trajectories per task) | 81.60 | 81.88 | +0.28 |
| intel-ai CT (official bytes, W4A4 runtime) | Intel, 4× B300, lm-eval | GSM8K 5-shot strict | 0.9553 | 0.9522 | −0.0030 (≈0.5 σ) |
| | | MMLU | 0.8886 | 0.8868 | −0.0018 (≈0.7 σ) |
| | | PIQA acc / acc_norm | 0.8466 / 0.8613 | 0.8390 / 0.8553 | −0.0076 / −0.0060 |
| | | HellaSwag acc / acc_norm | 0.7036 / 0.8713 | 0.7017 / 0.8688 | −0.0020 / −0.0026 |
| amd Quark MXFP4 | AMD, MI355/MI350, vLLM | GSM8K 8-shot flexible | 92.87 | 92.34 | −0.53 |
| | | GPQA Diamond 0-shot thinking (±2.33 CI) | 89.39 | 90.40 | +1.01 |
| amd Quark PTPC-FP8 | AMD | GSM8K 8-shot flexible | 92.95 | 92.95 | 0 |
| Intel W4A16 (INT4 experts, INT4 Engram, BF16 dense) | lvkaokao, 4× H200 | GSM8K raw 5-shot, thinking off, n=1319 | 92.87 | 93.93 / 94.01 | +1.06 / +1.14 |
| Intel MXFP4 Engram (twin build) | lvkaokao | same | 92.87 | 92.19 / 92.27 | −0.68 / −0.60 |
| MXFP4 Engram (vLLM PR #61530) | PR author | GSM8K | 0.966 | 0.967 | +0.001 |
| msuiche NVFP4 dense + Engram, measured through an FP8 re-encode (pessimistic) | msuiche, 8× H200, lm-eval 0-shot | MMLU (10 per subject) | 85.1 | 81.8 | −3.3 |
| | | ARC-c / ARC-e / HellaSwag | 59.5 / 83.5 / 71.5 | 61.5 / 83.5 / 68.5 | +2.0 / 0 / −3.0 |
| | | BoolQ / PIQA / WinoGrande | 87.5 / 82.5 / 68.0 | 87.0 / 81.5 / 69.5 | −0.5 / −1.0 / +1.5 |
| | | NIAH 32K (n=10) | 0.600 | 0.700 | +0.100 |
| sudoingx EXL3 2.7 bpw | sudoingx, 2× DGX Spark | HumanEval+ base / plus | 97.6 / 92.1 | 97.0 / 90.9 | −0.6 / −1.2 |
| | | MBPP+ base / plus | 91.0 / 77.5 | 91.3 / 78.6 | +0.3 / +1.1 |
| | | IFEval prompt strict (paired p = 0.13) | 89.5 | 87.6 | −1.9 |
| tacos4me prune 224 experts | tacos4me, 2× RTX PRO 6000, SGLang | GPQA Diamond | 90.9 (DeepSeek card, different harness) | 92.9 | not a matched pair |

Readings:

- Every 4-bit variant that keeps the expert values (NVFP4 casts, CT relabel, AMD MXFP4) lands within 1.2 points of the official checkpoint on every listed benchmark. Intel states its deltas as 0.4-0.9 standard errors, AMD gives a ±2.33-point interval for GPQA, and NVIDIA states no interval
- The only variant with a clear loss quantised the dense attention and shared-expert weights to 4 bits (msuiche, MMLU −3.3); its publisher attributes the loss to those tensors and not to the Engram tables

### KL divergence against the official checkpoint

KL values are comparable only within one protocol. Corpus, top-k truncation, window length and the reference run differ between protocols.

| Protocol | Variant | KL (nats) | Top-1 agreement | Perplexity change | Measured by, hardware |
|---|---|---:|---:|---:|---|
| AtomicChat: top-512, 4,096-token windows, 49,152 positions per corpus; neutral / code / agentic [4] | official, second run (noise floor) | 0.0160 / 0.0102 / 0.0054 | 96.13% / 97.69% / 98.67% | +0.01% / −0.06% / −0.04% | AtomicChat, 4× B200, vLLM |
| | NVFP4 experts, calibrated (FP8 Engram) | 0.0355 / 0.0201 / 0.0089 | 94.10% / 96.65% / 98.34% | +0.85% / +0.38% / +0.09% | same |
| | NVFP4 cast, `input_scale` 1.0 | 0.0346 / 0.0194 / 0.0086 | 94.29% / 96.77% / 98.37% | +0.73% / +0.40% / +0.10% | same |
| | diffbot EXL3 3.0 bpw + INT4 Engram, as served | 0.0545 / 0.0321 / 0.0101 | 92.9% / 96.0% / 98.2% | - | diffbot, 2× RTX PRO 6000 Max-Q, vLLM |
| | diffbot previous EXL3 2.0 bpw pack | 0.3613 / 0.2147 / 0.0766 | 80.4% / 88.5% / 94.7% | - | same |
| coolbho3k: 64 held-out records, 81,880 targets [33] | EXL3 3.0 bpw (current refit) | 0.04137 | 93.633% | 3.79768 → 3.81740 (+0.52%) | coolbho3k |
| sudoingx: 8-domain panel [27] | sudoingx EXL3 2.7 bpw | 0.0243 (0.0398 domain-weighted) | 95.57% | 1.4978 → 1.5167 | sudoingx, 2× DGX Spark |
| | Mia-AiLab EXL3 2.9 bpw | 0.0295 (0.0443) | 94.99% | → 1.5221 | same |
| | 0xSero EXL3 2.77 bpw | 0.0327 (0.0516) | 95.00% | → 1.5277 | same |
| jayleaton: 167,901 positions, as served [37] | jayleaton EXL3 2.8 bpw | 0.0469 | 94.06% | - | jayleaton, 2× DGX Spark |
| | Mia-AiLab EXL3 2.9 bpw | 0.0594 | 93.21% | - | same |
| drowzeys: top-20, 66,599 positions [39] | TR3 hybrid (EXL3 K3 + 64 MXFP4 experts) | 0.032 | 98.4% | - | drowzeys, 4× DGX Spark |
| | bot-lab-21 EXL3 3.5 bpw | 0.057 | 97.6% | - | same |
| Krishando: agent sessions 70,570 positions / general text 113,451 positions [36] | Krishando EXL3 2.86 bpw | 0.168 / 0.088 | 90.7% / 93.1% | +1.4% / +1.9% | Krishando |
| | Mia-AiLab EXL3 2.9 bpw (agent sessions) | 0.248 | 88.4% | - | same |
| Lucebox: top-256, 8,184 held-out fineweb-edu tokens [31] | DwarfStar `ds41f-q2` (IQ2_XXS / Q2_K) | 0.260 | 78.3% | 8.45 → 9.71 (+14.9%) | Lucebox |
| | Lucebox ROCMFP2S-MIX10 | 0.246 | 78.3% | → 9.45 | same |
| | Lucebox ROCMFP23 | 0.272 | 77.9% | → 9.80 | same |
| buddalaw: Italian legal conversations up to 156K tokens [23] | DwarfStar Q2 with 160 of 384 experts active | 0.098 (median 0.0001) | 92.5% | - | buddalaw |

Readings:

- Inside the AtomicChat protocol, the noise floor of the official checkpoint run twice is 0.016 KL on general text; NVFP4 adds about 0.019, the diffbot EXL3 3.0 bpw stack adds about 0.039
- The EXL3 packs between 2.7 and 3.5 bpw sit at 0.02-0.06 KL on five of the six EXL3 protocols; Krishando's protocol gives 0.088 (general) and 0.168 (agent sessions) for its 2.86 bpw pack and 0.248 for Mia-AiLab 2.9 bpw. The 2-bit files (DwarfStar Q2, diffbot's withdrawn 2.0 bpw pack) sit at 0.26-0.36 KL on general text. This comparison crosses protocols and is indicative only
- No GGUF variant from smalinin, vcruz305 or mxxm-t, and neither DwarfStar Q4 nor the NVIDIA MXFP4 Engram checkpoint, has a published KL measurement

### Lossless re-encodings

These change storage or block scales but keep every dequantised value; any output difference comes from the engine's arithmetic path.

| Checkpoint | Evidence |
|---|---|
| `LibertAIDAI` NVFP4 experts | expert bytes equal official bytes at 3 × 64 KiB samples of `layers.20.ffn.experts.7.w2.weight` [M-here]; publisher: 0 mismatches over 2.36 × 10⁹ elements [3] |
| `nvidia` and `s-zaizen` NVFP4 experts | bytes equal each other; against the official bytes only `0x8 → 0x0` nibbles differ (122,837 of 2,097,152 in 1 MiB) [M-here]; NVIDIA: all 16,986,931,200 blocks lossless with signed-zero canonicalisation [2] |
| `AtomicChat` NVFP4 experts | 12 experts × 3 projections dequantised identically, worst difference 0.0 [4] |
| `intel-ai` CT | 143,317 tensor comparisons, 0 mismatches [8] |
| JigSawPT, mxxm-t, smalinin, kernelpool MXFP4 GGUF experts | repack of the same E2M1 nibbles and E8M0 scales; JigSawPT 480/480 blocks checked [24] |
| `local-inference-lab` CSF | bit-exact restorable scale planes [17] |
| `PrimeIntellect` BF16 | FP8 and FP4 values times power-of-two scales are exact in BF16 [16] |

## Relevance to this workstation

Free VRAM for the two approved cards [E]: RTX PRO 6000 97,887 MiB total (`nvidia-smi` in `logs/deepseek-v41-survey-gpu.log`) minus 26,336 MiB held by another project's process at 18:53 = 71,551 MiB; RTX PRO 5000 73,415 MiB minus about 2,048 MiB for the display = 71,367 MiB. Sum about 139.6 GiB while the other process runs, about 165.3 GiB without it. Host RAM is 503 GiB.

| Checkpoint | Non-Engram part (must sit in VRAM or be streamed) | Engram tables (host RAM or disk) | Source |
|---|---:|---:|---|
| Official | 286.41 GiB | 188.83 GiB | [M-here] |
| nvidia / LibertAIDAI NVFP4 | 302.23 / 302.62 GiB | 97.28 GiB | [M-here] |
| diffbot EXL3 3.0 bpw | 205.98 GiB | 103.00 GiB | [M-here] |
| Mia-AiLab EXL3 2.9 bpw | 196.12 GiB | 188.83 GiB from the official shards | [M-here] |
| sudoingx EXL3 2.7 bpw | 182.79 GiB | 188.83 GiB from the official shards | [M-here] |
| LibertAIDAI REAP-256E | 196.42 GiB | 188.83 GiB from the official shards | [M-here] |
| tacos4me prune, 224 experts | about 174.4 GiB = 224/384 × 268.95 + 17.46 | 188.83 GiB | [E] |
| DwarfStar `ds41f-q2` / dongnhdev EngramQ4 | 151.77 GiB = 340.60 − 188.83 | 188.83 / 97.28 GiB | [M-here] header totals |
| smalinin `IQ2_XXS_GU-Q2_K_Down` | 151.36 GiB = 345.92 − 194.56 | 194.56 GiB (Q8_0) | [M-here] header totals |
| apetersson MixedQ2 | 157.33 GiB (BF16 dense) | not included | [M-here] |

- Only the 2-bit IQ2_XXS / Q2_K files fit the two cards' free VRAM, and only without the other project's 26 GiB process (151.4-151.8 GiB against about 165.3 GiB), leaving about 13.5 GiB for KV cache and buffers [E]. DwarfStar runs V4.1 on CUDA only on DGX Spark today [41]; smalinin's CUDA-only llama.cpp fork runs its files (speed published only for the Q2_K_Protected variant on six GPUs) [25]; the apetersson file has no runtime. These files also carry the highest measured loss (DwarfStar Q2: KL 0.260, perplexity +14.9%)
- Every published multi-card result above (diffbot, tacos4me, caiovicentino1) used tensor parallelism across two or four sm_120 cards; the cards do not name the operating system. The prior rounds E23/E24 measured tensor parallelism across cards under WSL2 at about 0.5× one card. Engine feasibility is the subject of the engine reports in this folder
- If an engine on this workstation offloads experts to host RAM, the checkpoints with value-identical experts (official, NVFP4, MXFP4 GGUF) carry no quantisation loss in the experts, and the MXFP4 Engram variant (nvidia, LibertAIDAI) halves the host-RAM table footprint at −0.41 to +1.20 points on NVIDIA's six benchmarks

## Open questions

1. Whether the NVIDIA and LibertAIDAI MXFP4 Engram tables are identical over the whole 49 GB per table, not only at the 4 sampled windows; then NVIDIA's evaluation transfers to the LibertAIDAI checkpoint that FreeToken PR #460 reads
2. Quality of the GGUF ladders that carry no measurement (smalinin, vcruz305, mxxm-t, DwarfStar Q4) on a common KL protocol against the official checkpoint
3. Whether any EXL3 pack loads in an engine that runs on sm_120 under WSL2 without tensor parallelism across cards
4. Whether vLLM PR #61530 (MXFP4 Engram) and llama.cpp PR #28696 (V4.1 runtime) merge

## Sources

All read on 2026-10-16. Hugging Face API metadata for every repository is at `https://huggingface.co/api/models/<repo>?blobs=true`.

1. Official model card and repository - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
2. NVIDIA NVFP4 checkpoint - https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4
3. LibertAI NVFP4 checkpoint - https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-NVFP4
4. AtomicChat NVFP4 checkpoint and KL protocol - https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-NVFP4-nvidia and https://huggingface.co/datasets/AtomicChat/DeepSeek-V4.1-Flash-NVFP4-metrics
5. s-zaizen NVFP4 - https://huggingface.co/s-zaizen/DeepSeek-V4.1-Flash-NVFP4
6. msuiche NVFP4 - https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-NVFP4
7. aidendle94 NVFP4 Engram - https://huggingface.co/aidendle94/DeepSeek-V4.1-Flash-NVFP4-Engram
8. Intel AutoRound MXFP4 CT - https://huggingface.co/intel-ai/DeepSeek-V4.1-Flash-MXFP4-Mixed-CT-AutoRound
9. AMD Quark MXFP4 - https://huggingface.co/amd/DeepSeek-V4.1-Flash-Quark-MXFP4
10. AMD Quark PTPC-FP8 - https://huggingface.co/amd/DeepSeek-V4.1-Flash-Quark-PTPC-FP8
11. Intel AutoRound W4A16 - https://huggingface.co/lvkaokao/DeepSeek-V4.1-Flash-W4A16-Engram-AutoRound and https://huggingface.co/INCModel3/DeepSeek-V4.1-Flash-W4A16-Engram-AutoRound
12. Intel AutoRound MXFP4 Engram - https://huggingface.co/lvkaokao/DeepSeek-V4.1-Flash-MXFP4-Engram-AutoRound
13. Intel AutoRound MXFP4 Engram v2 - https://huggingface.co/INCModel3/DeepSeek-V4.1-Flash-MXFP4-Engram-AutoRound
14. HLWQ Engram Q4 and Q5 - https://huggingface.co/caiovicentino1/DeepSeek-V4.1-Flash-HLWQ-Engram-Q4 and https://huggingface.co/caiovicentino1/DeepSeek-V4.1-Flash-HLWQ-Engram-Q5
15. FP4PTPC - https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-FP4PTPC and https://huggingface.co/yijuchen/DeepSeek-V4.1-Flash-FP4PTPC
16. BF16 export - https://huggingface.co/PrimeIntellect/DeepSeek-V4.1-Flash-bf16
17. Lossless CSF container - https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-lossless-CSF
18. REAP 272E - https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-REAP-272E
19. REAP 256E - https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-REAP-256E
20. Prune recipe for 2× RTX PRO 6000 - https://huggingface.co/tacos4me/DeepSeek-V4.1-Flash-Prune-2xRTX6K
21. DwarfStar GGUF - https://huggingface.co/antirez/deepseek-v4.1-flash-gguf
22. Q2 with 4-bit Engram - https://huggingface.co/dongnhdev/DeepSeek-V4.1-Flash-Q2-EngramQ4-GGUF
23. Domain-pruned Q2 - https://huggingface.co/buddalaw/DeepSeek-V4.1-Flash-buddalaw-K160-Q2-GGUF
24. JigSawPT GGUF - https://huggingface.co/JigSawPT/DeepSeek-V4.1-Flash-GGUF
25. smalinin GGUF - https://huggingface.co/smalinin/DeepSeek-V4.1-Flash-GGUF
26. vcruz305 GGUF - https://huggingface.co/vcruz305/DeepSeek-V4.1-Flash-GGUF
27. sudoingx EXL3 2.7 bpw - https://huggingface.co/sudoingx/DeepSeek-V4.1-Flash-EXL3-2.7bpw
28. mxxm-t GGUF - https://huggingface.co/mxxm-t/DeepSeek-V4.1-Flash-GGUF
29. apetersson mixed Q2 - https://huggingface.co/apetersson/DeepSeek-V4.1-Flash-MixedQ2-GGUF
30. GSQ-RCO GGUF - https://huggingface.co/pfeifferj/DeepSeek-V4.1-Flash-GSQ-RCO-GGUF
31. Lucebox ROCm GGUF and KL table - https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-ROCMFP23-GGUF
32. RANMA Engram and EXL3 GGUF - https://huggingface.co/SaturnHeaven/DeepSeek-V4.1-Flash-RANMA-Engram-GGUF and https://huggingface.co/SaturnHeaven/DeepSeek-V4.1-Flash-EXL3-3.0bpw-RANMA-EXL3-GGUF
33. coolbho3k EXL3 3 bpw - https://huggingface.co/coolbho3k/DeepSeek-V4.1-Flash-EXL3-3bpw
34. diffbot EXL3 for 2× RTX PRO 6000 - https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000
35. Mia-AiLab EXL3 - https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw and https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-3.0bpw
36. Krishando EXL3 2.86 bpw - https://huggingface.co/Krishando/DeepSeek-V4.1-Flash-EXL3-2.86bpw
37. jayleaton EXL3 2.8 bpw - https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-EXL3-2.8bpw
38. wrldsuksgo2mars EXL3 K3.25 - https://huggingface.co/wrldsuksgo2mars/DeepSeek-V4.1-EXL3-K3.25-v1
39. TR3 hybrid - https://huggingface.co/drowzeys/DeepSeek-V4.1-Flash-TR3-Hybrid
40. llama.cpp PR #28696 - https://github.com/ggml-org/llama.cpp/pull/28696
41. DwarfStar model guide - https://github.com/antirez/ds4/blob/main/docs/MODELS.md
42. ik_llama.cpp PR #2545 - https://github.com/ikawrakow/ik_llama.cpp/pull/2545
43. vLLM PR #61530, MXFP4 Engram tables - https://github.com/vllm-project/vllm/pull/61530
44. Other cards cited in the tables: https://huggingface.co/jeet0733/DeepSeek-V4.1-Flash-EXL3-C4h36, https://huggingface.co/0xSero/DeepSeek-V4.1-Flash-Spark, https://huggingface.co/bot-lab-21/DeepSeek-V4.1-Flash-EXL3-3.5bpw-Pollard, https://huggingface.co/pipenetwork/DeepSeek-V4.1-Flash-REAP25-MLX-mixed-4_8bit, https://huggingface.co/pipenetwork/DeepSeek-V4.1-Flash-REAP50-MLX-mixed-4_8bit, https://huggingface.co/rapid-mlx/DeepSeek-V4.1-Flash-REAP-2bit-MLX, https://huggingface.co/sayyidfareed/DeepSeek-V4.1-Flash-Next-DGX-Spark-512K, https://huggingface.co/AxionML/DeepSeek-V4.1-Flash-NVFP4, https://huggingface.co/TechnoBaptist/DeepSeek-V4.1-Flash-NVFP4, https://huggingface.co/meshapplied/DeepSeek-V4.1-Flash-Ternary-Latest, https://huggingface.co/pokey2025/DeepSeek-V4.1-Flash-ik-llama-GGUF, https://huggingface.co/kernelpool/DeepSeek-V4.1-Flash-MXFP4-GGUF
<!-- complete -->
