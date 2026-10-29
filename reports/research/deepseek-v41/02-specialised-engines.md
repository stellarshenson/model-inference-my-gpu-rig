# DeepSeek V4.1 Flash - DeepSeek-specific and newly released engines

Researched 2026-10-16. Every web source in the list at the end was read on 2026-10-16. Local facts name the command that produced them. This report extends and corrects `references/[research] DeepSeek V4.1 Flash.md` (2026-09-15).

No DeepSeek-specific engine runs V4.1 Flash across the RTX PRO 6000 and the RTX PRO 5000 in one process today. DwarfStar (ds4) accepts V4.1 on one discrete CUDA card with expert streaming, and one PR author measured 12.03 tok/s on an RTX PRO 6000 Server Edition, but the path is documented only for the DGX Spark. The only engine found that splits V4.1 layers across two unequal cards plus host RAM is ik_llama.cpp, which merged V4.1 on 2026-09-21 and has an open sm_120 NaN defect.

## Summary

| # | Finding | Verdict for this workstation |
|---|---|---|
| 1 | ds4 code accepts V4.1 on single-GPU CUDA for any non-ROCm build, with SSD expert streaming; the docs name only the DGX Spark [2][8] | Usable on the PRO 6000 alone; build with `make cuda CUDA_ARCH=sm_120`, because `make cuda-generic` fails on plain sm_120 [10][11] |
| 2 | ds4 rejects V4.1 with more than one GPU, with in-process tensor parallelism and with pipeline execution [8]; no PR adds them (search on 2026-10-16) [53] | The PRO 5000 has no role in ds4 V4.1 |
| 3 | ik_llama.cpp merged V4.1 on 2026-09-21: 20.41-20.73 tok/s decode on RTX A6000 + RTX 3090 + 251 GB host RAM (measured by the PR author) [39] | Only candidate for a joint 6000 + 5000 layer split; open sm_120 NaN defect [40] and long-context defect [41] |
| 4 | DeepSeek's FlashMLA (SM100/SM103 only since 2026-09-30), DeepGEMM main (SM90/SM100) and DeepEP (NVLink required) do not target sm_120 [27][29][31] | No DeepSeek kernel release helps sm_120; DeepGEMM's `nv_dev` branch carries SM120 kernels [30] |
| 5 | Strata has no DeepSeek support; the owner wrote on 2026-10-02 that it is "not on the roadmap now" [22] | Not a candidate |
| 6 | Vulkan engines measured on V4.1 (cortiq on one RTX PRO 6000 at 11.26 tok/s [43]; cachedMoE on Strix Halo [26]) need a Vulkan driver for the NVIDIA card | No NVIDIA Vulkan ICD exists in this environment (local check below) |
| 7 | Published two-card stacks (vLLM + ExLlamaV3, SGLang with pruned experts) run TP2 on two 96 GB cards under native Linux [44][45][46][47] | Do not fit as published: the second card here has 72 GB and drives the display, and tensor parallelism under WSL2 ran at about 0.5x one card (rounds E23/E24) |

## Workstation state read for this report

| Fact | Value | Command (2026-10-16 19:02) |
|---|---|---|
| RTX PRO 6000 Max-Q (nvidia-smi index 1) | 0 MiB used of 97,887 MiB, PCIe Gen5 x16 | `nvidia-smi --query-gpu=index,name,memory.used,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv` |
| RTX PRO 5000 72GB (index 2) | 917 MiB used of 73,415 MiB, PCIe Gen5 x8 | same command |
| RTX PRO 4000 (index 0) | 20,490 MiB used of 24,467 MiB | same command |
| Host RAM | 503 GiB total, 449 GiB available, 400 GiB page cache | `free -g` |
| Disk for model files | 1.2 TB available on `/home` (`/dev/sdd`, 2.5 TB) | `df -h / /home/lab` |
| Vulkan drivers | `asahi`, `gfxstream`, `intel_hasvk`, `intel`, `lvp`, `nouveau`, `radeon`, `virtio`; no NVIDIA ICD; `/usr/lib/wsl/lib` absent in this environment | `ls /usr/share/vulkan/icd.d /etc/vulkan/icd.d`; `ls /usr/lib/wsl/lib` |
| Logical CPUs | 64 | `nproc` |

The workflow brief recorded 26,336 MiB held on the PRO 6000 by another project's process at 18:53; at 19:02 the card showed 0 MiB. The estimates below give both cases.

## DwarfStar (ds4)

### V4.1 capability status on CUDA

Read at commit `fc80bd6` (2026-10-07, the newest commit on `main` on 2026-10-16) [8][9].

| Capability | Status | Source |
|---|---|---|
| V4.1 text on one CUDA GPU | Accepted by the engine gate for any CUDA build that is not ROCm (`DS4_HAS_DEEPSEEK41_GPU` is defined unless `DS4_NO_GPU` or `DS4_ROCM_BUILD`) | `ds4.c` lines 50-52 and 71689-71703 [8] |
| V4.1 documented hardware on CUDA | One DGX Spark with Q2 SSD streaming, or two Sparks with network tensor parallelism | [2][4] |
| V4.1 on several GPUs in one process | Rejected: the gate requires `n_gpus <= 1` and no `--cuda-tensor-parallel`; startup prints "V4.1 requires Metal or single-GPU CUDA per rank (optional network tensor parallelism)" | `ds4.c` 71689-71703 [8] |
| V4.1 pipeline execution (layer split across processes or cards) | Rejected by the same gate (`!load_slice`, distributed role must be none); "DSpark, pipeline execution and ROCm are not implemented for V4.1" | [2][8] |
| `--ssd-streaming` with multi-GPU placement | Rejected for every model: "--ssd-streaming is not compatible with multi-GPU placement" | `ds4.c` 72132 [8]; [11] |
| V4.1 network tensor parallelism | Two ranks, one GPU each, 50/50 expert split, about 81 GiB of main weights per rank, RDMA or `--transport tcp`; `--ssd-streaming` must be omitted | [6] |
| V4.1 DSpark, vision on CUDA | Not supported ("V4.1 vision requires Metal") | [2][8] |
| Engram | Read from the GGUF in every mode ("never loaded as a resident table"), with serial `pread` calls per decode step on Linux; the CUDA SSD path keeps the 189 GiB of tables on disk | [2][4][14] |
| Full-model pinning in SSD mode | Never: "Never pin or copy the complete model in SSD mode"; streamed experts pass through pools of four pinned staging buffers each (`cudaMallocHost`, sized per request); the QA record names two 8 MiB read-ahead staging buffers | `ds4_cuda.cu` 2207-2240, 2325-2345, 4009 [8]; [7] |
| Expert cache placement in SSD mode | Device memory of the first selected GPU; budget = device free memory minus an 8 GiB reserve on a discrete card (host memory on an integrated GPU) | `ds4_cuda.cu` 29000-29070 [8] |
| Read path for streamed experts | `O_DIRECT` by default on Linux; `DS4_CUDA_NO_DIRECT_IO=1` uses buffered reads, `DS4_CUDA_KEEP_MODEL_PAGES` keeps pages in the page cache | `ds4_cuda.cu` 2162, 4690 [8] |
| Build for sm_120 | `make cuda CUDA_ARCH=sm_120` maps to `sm_120a` with `DS4_CUDA_HAVE_MXF4=1`; `make cuda-generic` (`-arch=native`) produces plain `sm_120`, where the vendored MMQ code emits `kind::mxf4` instructions that ptxas rejects; fix PR #1190 is open | `Makefile` 41-49 [8]; `cuda/mmq/common.cuh` 260 [8]; [10][11] |
| Earlier sm_120 compile failure in `ds4.o` (issue #966, 2026-09-03) | Fixed on `main`: the calls are now inside `__APPLE__` guards and `g_tp_block_ctx` is defined for CUDA | `ds4.c` 78, 24679, 27511 [8]; [11] |

ds4 commits since 2026-09-15 that touch V4.1 on CUDA: "Let V4.1 single-token decode use the concurrent Engram reader" (2026-09-18) and "Improve V4.1 CUDA attention and Spark RDMA exchanges" (2026-10-05) [9]. No commit adds discrete-card, multi-GPU or pipeline support for V4.1.

### Measured V4.1 numbers on CUDA

| Hardware | Configuration | Decode tok/s | Prefill tok/s | Kind | Source |
|---|---|---:|---:|---|---|
| RTX PRO 6000 Blackwell Server Edition, one card, host RAM not stated | PR #1190 branch, Q2, `--ssd-streaming --ctx 4096`, 20 input tokens, 64 output tokens, "77.82 GiB planned" | 12.03 | 1.95 | measured by the PR author, single short run, "not comparative benchmarks" | [10] |
| One DGX Spark (GB10, 128 GB unified) | Q2 SSD, automatic cache (about 80 GiB), 3.2K prompt at 32K context, 256 output tokens | about 9.3 | about 100 | measured by ds4 maintainers | [7] |
| One DGX Spark | Q2 SSD, 64 GiB cache hint, 64K context, fresh 32K prompt | - | 384.45 | measured by ds4 maintainers | [7] |
| One DGX Spark | PR #1180 (open): 55% of experts cached, no pruning | 7.3 | 9.0 | measured by the PR author | [12] |
| One DGX Spark | PR #1180: router pruned to 8,546 live experts, `DS4_CUDA_V41_QUEUE_LAYERS=1` | 12.5-12.7 | 18.9-19.2 | measured by the PR author | [12] |
| One DGX Spark | PR #1083 (closed without merge): hits-first expert launch | 10.6-10.7 (against 9.6-9.8) | - | measured by the PR author | [13] |
| One DGX Spark, eight sessions | Q2 SSD native batching | 11.0 aggregate | - | measured by ds4 maintainers | [4] |
| Two DGX Sparks, direct RoCE | Q2 network tensor parallelism, 64K context | 21.8 | 411 (fresh 32K) | measured by ds4 maintainers | [4] |
| Two DGX Sparks | PR #1117 (open): parallel Engram reads probing the page cache first | 19.5-19.8 uncached (from 15.7-15.9) | - | measured by the PR author | [14] |

### ds4 V4.1 on this workstation (estimates)

Expert size in the Q2 GGUF, derived from the model guide (IQ2_XXS gate and up, Q2_K down [2]) and `config.json` (hidden 5120, expert width 2304): gate + up = 2 x 5120 x 2304 x 2.0625 / 8 = 6,082,560 bytes, down = 5120 x 2304 x 2.625 / 8 = 3,870,720 bytes, total 9,953,280 bytes per expert. All 15,360 routed experts take 142.4 GiB, so the non-routed part of the 152 GiB of main weights is about 9.6 GiB. The Spark check agrees: 8,546-8,700 slots [12] x 9,953,280 bytes = 79.2-80.6 GiB, the "about 80 GiB" automatic cache [7].

| Quantity | PRO 6000 empty | PRO 6000 with 26,336 MiB held by another process | Kind |
|---|---:|---:|---|
| Device memory | 95.6 GiB | 69.9 GiB | from `nvidia-smi` |
| Minus 8 GiB reserve, 9.6 GiB non-routed weights, about 7.1 GiB prefill reserve [7], about 3 GiB context and scratch | about 68 GiB expert cache | about 42 GiB expert cache | estimate |
| Expert slots | about 7,300 (48% of 15,360) | about 4,500 (29%) | estimate |
| Spark reference | 8,546-8,700 slots (55%) [12] | | measured by PR author |

- Decode on the PRO 6000 alone: same order as the 12.03 tok/s single run [10], estimate 10-15 tok/s on short prompts with an empty card; untested at long context
- The Spark profile spends 31 ms per token in Q8_0 non-routed matmuls [12]; an RTX PRO 6000 was measured streaming dense projections at 1,636 GB/s [47], so that share should shrink on this card (estimate, not measured)
- With 449 GiB available host RAM, the 340.60 GiB Q2 file [20] fits in the page cache. The default `O_DIRECT` read path bypasses it; `DS4_CUDA_NO_DIRECT_IO=1` with `DS4_CUDA_KEEP_MODEL_PAGES=1` would serve cache misses from RAM. On a V4 Flash discrete-GPU host this raised decode by about 52% (measured by an issue author on 2x RTX 4060 Ti, 128 GB RAM [17]). For V4.1 on this host it is an estimate
- ds4 SSD mode pins staging pools, not the 340.60 GiB file [8], so the unknown WSL2 pinned-memory limit above 63.3 GiB (open question 1 of the prior note) is unlikely to constrain it (estimate; pool sizes at run time not read)
- The PRO 5000 stays idle. Network tensor parallelism over TCP between two local processes would need about 81 GiB resident per rank [6]; the PRO 5000 has 71.7 GiB before the display reserve (estimate: does not fit)

### Open ds4 defects relevant to a discrete sm_120 card

| Item | State | Source |
|---|---|---|
| `make cuda-generic` fails on plain sm_120 (MMQ FP4 gating); fix in PR #1190 | PR open since 2026-10-07, no maintainer review | [10][11] |
| Illegal memory access in `indexer_topk_stream512_kernel` above about 32K-token prefills on RTX PRO 6000 (V4 Flash Q2); workaround `DS4_CUDA_NO_TOPK_STREAM=1`; V4.1 not tested | open | [15] |
| 81 GB V4 Flash Q2 resident on a 96 GB RTX PRO 6000 fails at session creation (arena fragmentation, dequant cache reserve); workaround environment variables listed in the issue | open | [16] |
| Two-GPU `--cuda-tensor-parallel` misclassified as single-tier (V4 Flash, 2x RTX PRO 6000) | open; V4.1 rejects this mode anyway | [18] |
| `download_model.sh ds41f-q2` reported "Model not found" by one user; another user's download started | open | [19] |

## Strata

- The owner closed the V4 Flash request on 2026-10-02: Strata is built around the Qwen3.8-Flash-Next architecture; DeepSeek V4 needs "a new loader, packer, kernels and drafter"; "not on the roadmap now" [22]
- PR #1518 (open, 2026-10-08, community author) ports DeepSeek V4 Flash, not V4.1, into a separate `dsv4_ext` directory; it mentions no Engram; tested on sm_89 and on an RTX 5070 Ti, where one of six tests fails with batched prefill; reported 2.05 tok/s decode on CUDA with IQ1_M (author smoke test, not a benchmark); no maintainer comment [23]
- PR #943 (closed, 2026-10-05) proposed `--engine deepmoe`, a bridge to the cachedMoE Vulkan engine for V4.1 on a Strix Halo; it states that it "does not port DeepSeek kernels into the CUDA/HIP engine" [24][26]
- Issue #2186 (open, 2026-10-12) points users to PolyStrata, a fork that adds other MoE models; DeepSeek is not among them [25]
- The Strata README (version 0.1.44.1, 2026-10-13) names Qwen3.8-Flash-Next as the model Strata runs and does not mention DeepSeek [21]

## DeepSeek's own releases since 2026-09-15

| Release | Date | sm_120 status | Relevance to this workstation | Source |
|---|---|---|---|---|
| FlashMLA 2026.09.30 release | 2026-09-30 | Removed Hopper and V3/V3.2/V4.0 support, changed the FP8/FP4 KV cache format; requirements "NVIDIA SM100 / SM103 GPU", CUDA 13.1+ | None. Issue #124 (open, last comment 2026-10-01): with `sm_120a` the tree compiles, but sparse decode kernels fail to launch because the shared-memory plan assumes 227 KiB per block and sm_120 offers about 100 KB | [27][28] |
| FlashMLA ABI-stable wheels | 2026-10-15 | unchanged | None | [27] |
| DeepGEMM public release 26/09/30 and 2026-10-14 update | 2026-09-30, 2026-10-14 | `main` requires SM90 or SM100 | None on `main`. The `nv_dev` branch merged SM120 kernels on 2026-09-23 (PR #447), including DSv4.1 MXFP8/MXFP4 sparse and paged MQA logits; no SM120 Mega MoE; no model-serving validation claimed | [29][30] |
| DeepEP V2.5 | 2026-09-29 | Hopper or newer | None: requires NVLink for intranode communication; adds `EngramBuffer` with multi-layer Engram storage on GPU or CPU | [31] |
| Reference inference code (`inference/` in the model repository) | 2026-10-12 | Uses TileLang kernels; runs with `torchrun` over a converted per-rank checkpoint (`MP=8` default) | Correctness reference only. Changes: indexer K-cache selection fix (discussion #12, merged 2026-10-12), TileLang 0.1.8 → 0.1.12, `act_quant` applied before the `wo_a` einsum | [32][33][34] |
| Chat template, encoding fix | 2026-10-01, 2026-10-16 | - | Affects prompt formatting in every engine | [32] |

The indexer fix matters for every engine whose V4.1 graph followed the 2026-09-10 reference: on CPU with random weights, decode positions 200-223 disagreed with a one-shot prefix (maximum logit difference 1.991, argmax agreement 34/48) before the fix and agreed after it (4.029e-5, 48/48) (measured by a discussion participant) [33].

## Engines and forks that target V4.1 on workstation cards

| Engine | V4.1 since | Backend | One NVIDIA card + host RAM | Two unequal cards | Status for this workstation | Source |
|---|---|---|---|---|---|---|
| ds4 | 2026-09-12 (GGUF) | CUDA, Metal | Yes, SSD streaming, documented on Spark only | No | Candidate for the PRO 6000 alone | [2][8][20] |
| ik_llama.cpp | merged 2026-09-21 (PR #2455) | CUDA + CPU | Yes, experts on CPU with `-ot`, Engram memory-mapped | Yes, per-layer expert placement on several GPUs plus CPU | Candidate for 6000 + 5000; sm_120 defect #2519 open | [39][40][42] |
| llama.cpp fork `JigSawPT/llama.cpp` branch `dsv41-porte` | 2026-09-11 | CUDA | Yes: VRAM expert cache plus pinned RAM tier plus NVMe | Not documented | Tested on Windows only; "Linux is untested on this branch" | [35][36] |
| cortiq (CMF runtime, Rust) | repository dated 2026-09-10 | Vulkan via wgpu, CPU fallback | Yes, measured on one RTX PRO 6000 | Not documented | Needs an NVIDIA Vulkan driver, absent here | [43] |
| vLLM + `vllm-exl3` plugin (diffbot, nktlabs, satgeze recipes) | 2026-09 onward (nktlabs dated 2026-09-12) | CUDA sm_120 patches | No: TP2 on two 96 GB cards | Asymmetric pair needs `NCCL_P2P_DISABLE=1` (NCCL init deadlock reported) | Does not fit as published | [44][45][46] |
| SGLang dsv4.1 branch with pruned experts (tacos4me) | 2026-09-13 | CUDA sm_120 | No: TP2, 224 of 384 experts per layer resident | No | Does not fit as published; pruning changes model output | [47] |
| cachedMoE | public by 2026-10-02 (Strata PR #943); last commit 2026-10-07 | Vulkan, RADV only | "portability to other GPUs is not established" | No | Not usable here | [24][26] |
| Lucebox `luce_server` | GGUF dated 2026-10-05 | HIP for V4.1 | "CUDA builds: refused" for V4.1 | - | Not usable here | [49] |
| ds4-argodrive fork | 2026-09-27 | Metal measurements only | Not documented on CUDA | - | Not usable here | [52] |
| mlx-serve + mlx-stream, GreenBitAI `gbx_lm` | 2026-10-07, 2026-10-15 | Apple Silicon | - | - | Not usable here | [54][55] |
| llama.cpp mainline | PR #28696 open, updated 2026-10-10 | - | No V4.1 runtime merged | - | Not usable without a fork | [51] |

### ik_llama.cpp

- PR #2455 (merged by ikawrakow 2026-09-21) adds the `deepseek41` architecture: shared compressed streams, index keys from the pooled latent, Engram tables kept in the file mapping and read by row with `posix_madvise(WILLNEED)` prefetch [39]
- Follow-ups merged: separate V4.1 graph (#2512, 2026-09-26), DSpark draft loading (#2522, 2026-09-25), vision projector (#2545, 2026-09-28), compressed-stream state in sequence saves (#2601, 2026-10-06) [42][53]
- `GGML_CUDA_NO_PINNED_WEIGHTS=1` (PR #2444, merged 2026-09-15) keeps CPU-placed weights memory-mapped instead of pinned; the V4.1 PR needed it because "283 GiB of pinned weights do not fit in 251 GB of RAM" [39][53]

| Hardware | Configuration | Decode tok/s | Kind | Source |
|---|---|---:|---|---|
| Threadripper PRO 5975WX, 251 GB RAM, RTX A6000 + RTX 3090 (sm_86), Ubuntu 24.04, CUDA 13.0 | Q3_K_M 323 GiB, `-c 16384 -ngl 99 -t 32`, experts of six layers on the two cards, rest on CPU | 20.41-20.73 new prompts; 21.21-21.22 cached | measured by the PR author | [39] |
| same | Engram prefetch, six new prompts | 13.6 → 18.4 | measured by the PR author | [39] |
| EPYC 7C13, 512 GB DDR4, 2x RTX PRO 6000 | Q8_0 with MXFP4 experts, all routed experts on CPU, attention on the cards | about 19, output incorrect on longer prompts | reported by the issue author | [40] |

Open defects:

- #2519 (open since 2026-09-23): all-NaN logits and illegal memory access when MXFP4 routed experts are placed on CUDA sm_120 cards; the maintainer has no sm_120 card; a user proposed an unmerged graph-ordering fix on 2026-10-15 [40]
- #2683 (open since 2026-10-15): the model loses earlier context in agentic sessions above about 200K tokens, with no error; the maintainer suspects "a numerical precision problem" [41]
- Estimate for this workstation: placing expert layers on both the PRO 6000 and the PRO 5000 moves only one hidden-state vector per token across cards, so the missing peer-to-peer path costs little; decode at least comparable to the 20.4-20.7 tok/s measured with six GPU layers on sm_86 cards, if the sm_120 path computes correctly. Not measured

### JigSawPT llama.cpp fork on one RTX 5090

| Configuration (RTX 5090 31.8 GiB, 125.7 GiB RAM, PCIe 5 NVMe, Windows, CUDA 13.0) | Decode tok/s | Kind | Source |
|---|---:|---|---|
| Buffered reads, VRAM cache 18 GiB, pinned RAM tier 72 GiB, new content | 5.12 | measured by the author | [36] |
| Same prompt repeated, experts resident | 21.27 | measured by the author | [36] |
| `--moe-stream-direct` (O_DIRECT), first pass, 4 prompts x 64 tokens (2026-09-23) | 8.9-10.0 | measured by the author | [35][36] |
| `--moe-stream-direct`, RAM tier 0 / 32 / 64 / 72 GiB | 3.9 / 6.2 / 8.0 / 8.3 | measured by the author | [36] |

- Expert working set: 105 GiB at 128 tokens, 26 new experts per token in the tail [36]
- A larger VRAM cache (13 → 22 GiB) changed nothing on the buffered path; a RAM tier above 72 GiB was slower (88 GiB: 3.9-4.1) because it took page cache from the Engram tables [36]
- DSpark drafting reached 51-97% acceptance and gave no gain on this disk-bound machine [35]
- Estimate for the PRO 6000: a VRAM cache of 60-70 GiB plus a pinned RAM tier covers most of the 105 GiB working set, so decode should move toward the 21.27 tok/s resident figure; the pinned tier size is bounded by the unmeasured WSL2 pinned-memory limit above 63.3 GiB

### cortiq on one RTX PRO 6000

- Measured by the publisher on one RTX PRO 6000 96 GB, about 234 GiB available RAM, 13.6-core CPU quota, 88 GiB GPU budget, `dsv41-q4tp.cmf` (498.99 GB, Q4TP experts, lossless FP8 Engram): 7.08 tok/s on the first request, 11.26 tok/s on a repeated request, 64-token response with 42 tokens timed [43]
- DSpark is not executed by this runtime [43]
- The GPU path uses Vulkan (`WGPU_BACKEND=vulkan`) [43]; this environment has no NVIDIA Vulkan ICD, so the card would not be visible to it (local check)

### Two-card vLLM and SGLang stacks (native Linux, two 96 GB cards)

| Stack | Decode, 1 stream | Host RAM | Notes | Source |
|---|---:|---|---|---|
| diffbot EXL3 3.0 bpw, vLLM TP2, 4,608 cold experts in pinned host RAM, DSpark | 159 tok/s on agentic sessions; 74.4 on a 2K synthetic prompt | about 230 GiB, mostly pinned | Plan "sized for two 96 GB cards with ~2.5 GB per card used by another process"; vLLM custom all-reduce disabled | measured by publisher [44] |
| nktlabs Engram disk prestage overlay on the diffbot 2.0 bpw pack | 80.2 tok/s (26.1 without prestage) | 18 GB resident | Engram rows read with `preadv` before the CUDA graph | measured by publisher [45] |
| satgeze EXL3 2.0 bpw, vLLM TP2 | 89-94 tok/s at 2K | not stated | "P2P-enabled NCCL init deadlocks on asymmetric Blackwell pairs"; fix `NCCL_P2P_DISABLE=1` | measured by publisher [46] |
| tacos4me SGLang TP2, pruned to 224 experts per layer | 141 tok/s | about 190 GB for pinned Engram | Unpruned NVMe streaming reference: 8-9 tok/s | measured by publisher [47] |

All four use tensor parallelism over two 96 GB cards. On this workstation the second card has 71.7 GiB and drives the display, and tensor parallelism under WSL2 ran at about 0.5x one card (rounds E23/E24). None of the four documents a layer split or an asymmetric memory plan.

## Reports of V4.1 on one RTX PRO 6000 or one RTX 5090 plus host RAM

| Report | Card | Host RAM | Engine and checkpoint | Decode tok/s | Kind | Source |
|---|---|---|---|---|---|---|
| ds4 PR #1190, 2026-10-07 | RTX PRO 6000 Server Edition | not stated | ds4 PR branch, Q2 340.60 GiB, SSD streaming, ctx 4096 | 12.03 | measured by PR author, one 64-token run | [10] |
| infosave CMF model card | RTX PRO 6000 96 GB | about 234 GiB available | cortiq Vulkan, Q4TP 498.99 GB | 7.08 first, 11.26 repeated | measured by publisher | [43] |
| JigSawPT report, 2026-09-11 and 2026-09-23 | RTX 5090 31.8 GiB | 125.7 GiB | llama.cpp fork, MXFP4 + FP8 Engram GGUF 502 GB | 5.12 buffered; 8.9-10.0 with O_DIRECT; 21.27 resident | measured by author | [35][36] |
| dbirks/home-k8s issue #127, 2026-09-14 | RTX PRO 6000 96 GB | 46-48 GB | vLLM plan, no runs | none measured | plan only; repeats the cortiq numbers | [50] |
| HF discussion #52, 2026-09-15 | Apple M5 Max | 128 GB | ds4 | not a CUDA report; a 512-token chunk selects 187 of 384 experts per layer, reading only selected experts gave 1.70x prompt processing | measured by author | [38] |

No r/LocalLLaMA thread with V4.1 Flash numbers on one RTX PRO 6000 or RTX 5090 was returned by web searches on 2026-10-16.

## Model-level caveat

Discussion #72 (2026-10-12) reports thinking-phase repetition loops in 2 of 65 rounds (3.1%) on 4x RTX PRO 6000 with vLLM TP4, reproduced on the official DeepSeek API with the same conversation, and more frequent loops with DSpark enabled (claimed by the reporter; one other user replied "same with u") [37].

## Corrections to the 2026-09-15 note

| Prior statement | Correction | Source |
|---|---|---|
| ds4: "No discrete-GPU V4.1 configuration documented" | Still undocumented, but the code accepts V4.1 on any single CUDA card, and a PR author measured 12.03 tok/s on an RTX PRO 6000 Server Edition | [8][10] |
| ds4: `make cuda-generic` layer placement across several cards (for V4 Flash) | `make cuda-generic` does not build on plain sm_120 on current `main`; use `make cuda CUDA_ARCH=sm_120`. V4.1 rejects multi-GPU placement | [8][10][11] |
| llama.cpp: "A community 501.8 GB MXFP4 GGUF exists but needs a fork" | The fork is `JigSawPT/llama.cpp` branch `dsv41-porte`, measured on an RTX 5090 (table above); ik_llama.cpp merged V4.1 on 2026-09-21; mainline PR #28696 is still open | [35][39][51] |
| vLLM row: "FlashMLA sparse runs only on SM90a and SM100f" | Since 2026-09-30 FlashMLA `main` supports only SM100/SM103; Hopper support was removed | [27] |
| Open question 4: "Whether DwarfStar adds V4.1 pipeline execution for discrete CUDA cards" | Not as of commit `fc80bd6` (2026-10-07); no open PR found | [8][9][53] |
| SGLang 4x RTX PRO 6000 source `0xSero/deepseek-v4.1-flash-4x-rtx-pro-6000` | The repository now resolves to `sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000` | (web search result, 2026-10-16) |

New checkpoints relevant to these engines: `nvidia/DeepSeek-V4.1-Flash-NVFP4` revision of 2026-10-14 stores Engram as MXFP4 (about 400 GiB in total, lossy at about 12% relative L2 error on the table), needs vLLM PR #61530, tested on GB300 [48]; `antirez/deepseek-v4.1-flash-gguf` holds Q2 340.60 GiB and Q4 482.98 GiB in two parts [20].

## Open questions

1. Does ds4 V4.1 Q2 SSD streaming start and decode correctly on the RTX PRO 6000 Max-Q under WSL2? Check: build with `make cuda CUDA_ARCH=sm_120`, run the PR #1190 smoke command with `CUDA_VISIBLE_DEVICES` set to the PRO 6000, then the QA reference workload [7]
2. Does `DS4_CUDA_NO_DIRECT_IO=1 DS4_CUDA_KEEP_MODEL_PAGES=1` raise V4.1 decode on this 503 GiB host? Check: A/B with `ds4-bench --teacher-forced-decode` [7][17]
3. Does `O_DIRECT` work on the overlay filesystem that holds `/home` in this environment? Not checked
4. Does ik_llama.cpp compute V4.1 correctly on sm_120 with non-MXFP4 expert types (for example Q3_K_M) placed on CUDA? Check: perplexity against the CPU-only run, as in PR #2455 [39][40]
5. Does the DeepSeek indexer fix (discussion #12) apply to the ds4 and ik_llama.cpp V4.1 graphs? ik_llama.cpp PR #2507 on index keys is still open [33][53]

## Sources

All read on 2026-10-16.

1. DwarfStar README - https://github.com/antirez/ds4/blob/main/README.md
2. DwarfStar model guide, DeepSeek V4.1 Flash - https://github.com/antirez/ds4/blob/main/docs/MODELS.md#deepseek-v41-flash
3. DwarfStar CUDA multi-GPU guide - https://github.com/antirez/ds4/blob/main/docs/CUDA_MULTI_GPU.md
4. DwarfStar DGX Spark guide - https://github.com/antirez/ds4/blob/main/docs/DGX_SPARK.md
5. DwarfStar SSD streaming guide - https://github.com/antirez/ds4/blob/main/docs/SSD_STREAMING.md
6. DwarfStar distributed guide - https://github.com/antirez/ds4/blob/main/docs/DISTRIBUTED.md
7. DwarfStar QA record, section 17 (CUDA SSD streaming, reference workloads) - https://github.com/antirez/ds4/blob/main/QA_BEFORE_RELEASES.md
8. DwarfStar source at commit `fc80bd6` (`ds4.c`, `ds4_cuda.cu`, `ds4_gpu.h`, `Makefile`, `cuda/mmq/common.cuh`, `cuda/mmq/mma.cuh`) - https://github.com/antirez/ds4/tree/fc80bd695da76ee14bcb86820bf900a5cdfda806
9. DwarfStar commit feed - https://github.com/antirez/ds4/commits/main.atom
10. DwarfStar PR #1190, RTX PRO 6000 build fix - https://github.com/antirez/ds4/pull/1190
11. DwarfStar issue #966, build failures on RTX PRO 6000 - https://github.com/antirez/ds4/issues/966
12. DwarfStar PR #1180, V4.1 expert hit profiler - https://github.com/antirez/ds4/pull/1180
13. DwarfStar PR #1083, hits-first expert launch - https://github.com/antirez/ds4/pull/1083
14. DwarfStar PR #1117, parallel Engram reads on Linux - https://github.com/antirez/ds4/pull/1117
15. DwarfStar issue #847, top-k illegal memory access on sm_120 - https://github.com/antirez/ds4/issues/847
16. DwarfStar issue #912, session OOM on a 96 GB card - https://github.com/antirez/ds4/issues/912
17. DwarfStar issue #477, page-cache residency on discrete GPUs - https://github.com/antirez/ds4/issues/477
18. DwarfStar issue #1032, two-GPU tensor parallel OOM - https://github.com/antirez/ds4/issues/1032
19. DwarfStar issue #1189, V4.1 GGUF download failure - https://github.com/antirez/ds4/issues/1189
20. DwarfStar V4.1 GGUF file sizes - https://huggingface.co/api/models/antirez/deepseek-v4.1-flash-gguf?blobs=true
21. Strata README and commit feed - https://github.com/Niko1221/Strata
22. Strata issue #479, DeepSeek V4 Flash request - https://github.com/Niko1221/Strata/issues/479
23. Strata PR #1518, DeepSeek V4 Flash port - https://github.com/Niko1221/Strata/pull/1518
24. Strata PR #943, deepMoE Vulkan backend - https://github.com/Niko1221/Strata/pull/943
25. Strata issue #2186, other MoE models - https://github.com/Niko1221/Strata/issues/2186
26. cachedMoE README - https://github.com/acupof-ai/cachedMoE
27. FlashMLA README and commit feed - https://github.com/deepseek-ai/FlashMLA
28. FlashMLA issue #124, sm_120 support - https://github.com/deepseek-ai/FlashMLA/issues/124
29. DeepGEMM README and commit feed - https://github.com/deepseek-ai/DeepGEMM
30. DeepGEMM PR #447, SM120 kernels on `nv_dev` - https://github.com/deepseek-ai/DeepGEMM/pull/447
31. DeepEP README and commit feed - https://github.com/deepseek-ai/DeepEP
32. DeepSeek-V4.1-Flash repository commits, `inference/README.md`, `inference/requirements.txt` - https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash/commits/main
33. Discussion #12, indexer K-cache fix - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/discussions/12
34. Commit `4dd75a8b44`, reference code update - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/commit/4dd75a8b44
35. Discussion #37, V4.1 on one RTX 5090 - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/discussions/37
36. JigSawPT report, DeepSeek-V4.1-Flash on one RTX 5090 - https://github.com/JigSawPT/deepseek-v41-flash-on-5090
37. Discussion #72, reasoning loops with DSpark - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/discussions/72
38. Discussion #52, expert reads during SSD prefill - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/discussions/52
39. ik_llama.cpp PR #2455, add DeepSeek-V4.1 - https://github.com/ikawrakow/ik_llama.cpp/pull/2455
40. ik_llama.cpp issue #2519, NaN on sm_120 - https://github.com/ikawrakow/ik_llama.cpp/issues/2519
41. ik_llama.cpp issue #2683, long-context context loss - https://github.com/ikawrakow/ik_llama.cpp/issues/2683
42. ik_llama.cpp V4.1 side artifacts and merged PR list - https://huggingface.co/pokey2025/DeepSeek-V4.1-Flash-ik-llama-GGUF
43. cortiq CMF conversion, measured on RTX PRO 6000 - https://huggingface.co/infosave/DeepSeek-V4.1-Flash-cmf
44. diffbot EXL3 3.0 bpw for 2x RTX PRO 6000 - https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000
45. nktlabs Engram disk prestage - https://huggingface.co/nktlabs/dsv41-flash-engram-disk-prestage
46. satgeze EXL3 2.0 bpw for dual RTX PRO 6000 - https://huggingface.co/satgeze/DeepSeek-v4.1-Flash-EXL3-2.0bpw-Ablit-EngramQ4-SM120-Dual-RTX-Pro-6000
47. tacos4me pruned SGLang recipe for 2x RTX PRO 6000 - https://huggingface.co/tacos4me/DeepSeek-V4.1-Flash-Prune-2xRTX6K
48. NVIDIA NVFP4 checkpoint - https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4
49. Lucebox DS41 guide - https://github.com/Luce-Org/lucebox/blob/main/server/docs/DS41.md
50. dbirks/home-k8s issue #127 - https://github.com/dbirks/home-k8s/issues/127
51. llama.cpp PR #28696, add DeepSeek V4.1 - https://github.com/ggml-org/llama.cpp/pull/28696
52. argodrive README - https://github.com/argonautlabsai/argodrive
53. GitHub issue search API queries over `antirez/ds4`, `ikawrakow/ik_llama.cpp`, `Niko1221/Strata`, `deepseek-ai/*` and `ggml-org/llama.cpp` - https://api.github.com/search/issues
54. mlx-stream streaming repack (Apple Silicon) - https://huggingface.co/OpensourceWTF/DeepSeek-V4.1-Flash-streaming-repack-exl3-3.0bpw
55. GreenBitAI 4-bit paged (Apple Silicon) - https://huggingface.co/GreenBitAI/DeepSeek-V4.1-Flash-4bit-paged

<!-- complete -->
