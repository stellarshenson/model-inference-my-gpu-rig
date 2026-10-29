# DeepSeek V4.1 Flash - hybrid GPU and CPU engines

Researched 2026-10-16. Every web source in the Sources list was read on 2026-10-16. Local facts carry the command that produced them (codes L1-L9). This report extends and corrects the 2026-09-15 note `references/[research] DeepSeek V4.1 Flash.md` for engines that split the model between GPU memory, host RAM and disk.

Number labels: **measured** (by whom, on which hardware), **claimed** (stated by a source without a published log or method), **estimate** (derived in this report; the derivation is shown).

## Summary

- FreeToken serves V4.1 Flash from `main` since PR #603 merged on 2026-10-07. It uses the official checkpoint (FP8 dense weights, MXFP4 routed experts), CUDA graphs and a hybrid CPU+GPU expert path. The maintainer measured 40.52 and 40.68 tok/s batch-1 decode on one RTX PRO 6000 Blackwell Server Edition 96 GiB [4]. FreeToken runs on one GPU only, so the PRO 5000 has no role in it. No other hybrid engine has a V4.1 measurement on a 96 GB Blackwell card
- FreeToken PR #460 (the NVFP4 branch of the 2026-09-15 note) is still open, received one merge commit after 2026-09-15 (on 2026-09-16), and a maintainer stated it will be closed in favour of #603 [1][2]
- KTransformers has no upstream V4.1 support: issue #2213 is open with no maintainer reply. One community build (an SGLang V4.1 tree plus a kt-kernel patch) measured 27.6-28.0 tok/s decode on 2x RTX 5070 Ti 16 GB (sm_120) plus dual EPYC 7452 with 512 GB RAM [17][20]
- ik_llama.cpp merged V4.1 (PR #2455, 2026-09-21) and the DSpark drafter (PR #2522), but issue #2519 (open) reports NaN logits and illegal memory access when MXFP4 routed experts run on sm_120 cards, on a host with 2x RTX PRO 6000 [24][25][26]
- llama.cpp PR #28696 now carries the runtime graph, not conversion only, and is still unmerged [21]
- fastllm (V4.1 merged 2026-09-13) and LvLLM (V4.1 with an SM120 fix and DSpark) both keep routed experts on the CPU, but their stated host memory (about 520 GB resident; about 590 GB peak) exceeds this host (503.2 GiB = 540.3 GB total, 447-449 GiB available) [30][32][L2]
- No hybrid engine has a measured V4.1 configuration on two sm_120 cards under WSL2. For the joint PRO 6000 + PRO 5000 use agreed on 2026-10-16: FreeToken is single-GPU, ik_llama.cpp layer split fails on sm_120 (#2519), fastllm layer split does not fit host RAM, KTransformers needs a community SGLang tree that has only run on native Linux (implied by its `/sys` settings)

## Workstation facts used

| Fact | Value | Source (command) |
|---|---|---|
| CPU instruction sets | AVX2, FMA, AVX-512 F/DQ/CD/BW/VL/IFMA/VBMI/VBMI2/VNNI/BF16/BITALG/VPOPCNTDQ present; no `amx_*` flag | L1: `grep -o -w -E 'amx[a-z0-9_]*\|avx512[a-z0-9_]*\|avx_vnni\|avx2\|fma' /proc/cpuinfo \| sort \| uniq -c` (run 2026-10-16) |
| CPU topology | Threadripper PRO 7975WX, 32 cores / 64 threads, 1 NUMA node | L1: `lscpu` (`logs/deepseek-v41-survey-cpu.log`) |
| Host RAM | MemTotal 527,649,344 kB = 503.2 GiB; MemAvailable 448.6 GiB at 18:4x, 447 GiB at 19:06 | L2: `grep ... /proc/meminfo`, `free -g` (`logs/deepseek-v41-survey-memory.log`; `free -g` run 2026-10-16 19:06) |
| Locked-memory limit | `ulimit -l` unlimited | L2: `ulimit -l` (memory log) |
| `/dev/shm` | 64 MiB; round E23 needed a remount to 4 GiB plus `NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0` for NCCL, and the remount does not survive a restart | L2: `df -h /dev/shm` (memory log); `docs/experiments/quantized-inference-experiments.md` line 1345-1346 |
| Host RAM read bandwidth | 149.6 GB/s best, 135.9 GB/s median at 32 threads (4 GiB arrays); measured by the rig-survey agent | L3: `timeout 110 python3 scratchpad/ram_bw.py` (`logs/deepseek-v41-survey-ram-bw.log`) |
| PCIe, pinned host-to-device | PRO 6000: 56.69 GB/s aggregate (2 GiB pinned buffer); PRO 5000 (x8): 28.8 GB/s | L4: `CUDA_VISIBLE_DEVICES=1 python3 scratchpad/pcie_bw.py` (`logs/deepseek-v41-survey-pcie-copy.log`); `01-rig-survey.md` line 8 |
| Pinned host memory proven | 46.84 GiB in one allocation (Strata); FreeToken held 63.3 GiB of expert banks with no pinned-memory error; the upper limit was never probed | `01-rig-survey.md` lines 12 and 133; `docs/recipes/r11-qwen38-flash-next-freetoken.md` line 27 |
| Checkpoint disk | Hyper-V virtual disk `sdd`, 1.2 TB free; no `/dev/nvme*`; sequential O_DIRECT read 3.3-4.2 GB/s; random 4 KiB latency not measured | L5: `lsblk`, `df -h`, `timeout 115 dd ... bs=64M count=256 iflag=direct` (`logs/deepseek-v41-survey-disks.log`, `logs/deepseek-v41-survey-nvme-read.log`); `df -h /home/lab/.cache` at 19:06 |
| GPU state | PRO 6000 97,887 MiB, 0 MiB used at 19:06 (another project's process held 26,336 MiB at 18:53 per the workflow brief); PRO 5000 73,415 MiB, 917 MiB used, PCIe Gen5 x8; driver 616.92 | L6: `nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader` (run 2026-10-16 19:06); `logs/deepseek-v41-survey-gpu.log` |
| Software | torch 2.14.1+cu130; nvcc 13.2 | L6: survey GPU log |
| Local llama.cpp clones | `vendor/ik_llama.cpp` at 84f7631 (2026-07-02), `vendor/llama.cpp` at 4fc4ec5 (2026-07-01); neither contains `deepseek41` code | L7: `git -C vendor/<repo> log -1 --format='%h %cd %s' --date=short`; `grep -rl -i deepseek41 vendor/<repo>/src` (no output) |
| Local FreeToken | `tmp/freetoken/` holds only scripts; the `.venv` with nightly e0886ccfb (r11) is gone, and that commit predates PR #603 | L8: `ls -a tmp/freetoken`; `docs/recipes/r11-qwen38-flash-next-freetoken.md` line 8 |
| Multi-GPU traffic floor | NCCL all-reduce under WSL2: busbw 25.8 GB/s, 74 us latency floor flat to 1 MiB (round E23-H74) | L9: `docs/experiments/quantized-inference-experiments.md` line 106 |

## Engine status

| Engine | V4.1 Flash status on 2026-10-16 | sm_120 evidence for V4.1 | WSL2 evidence for V4.1 | Source |
|---|---|---|---|---|
| FreeToken `main` | Merged, PR #603 (2026-10-07): text and images, official checkpoint | Measured on RTX PRO 6000 Blackwell Server Edition 96 GiB [4]; PR #657 author validated on a rented 96 GB RTX PRO 6000 with 1.4 TB RAM [9] | None for #603; PR #460 ran on WSL2 with an RTX 5090 [3] | [4][5][9] |
| FreeToken PR #460 | Open, superseded by #603; last commit 2026-09-16 | RTX 5090 smoke tests [3] | Yes, RTX 5090 + 512 GiB host [3] | [1][2][3] |
| KTransformers (kt-kernel + SGLang) | Not upstream; issue #2213 open; community build only | Community build on 2x RTX 5070 Ti [20] | None | [17][20] |
| llama.cpp | PR #28696 open (conversion + runtime + chat template); 2 approving reviews required, none given | None found | None found | [21] |
| ik_llama.cpp | Merged: #2455 architecture (2026-09-21), #2512 separate V4.1 graph, #2522 DSpark draft, #2545 vision | Issue #2519 open: NaN logits / illegal memory access with MXFP4 experts on sm_120 | None found | [24][25][26][28] |
| fastllm | Merged: PR #727 (2026-09-13); PR #753 (TP fixes) open | Not tested; PR tested on SM86 | None found | [30][31] |
| LvLLM (vLLM + lk_moe) | Listed as supported, SM120 "fixed", spec decoding "dspark" | Claimed: 2x RTX 5060 Ti TP2 [32] | Not mentioned; Linux wheel only | [32] |
| DwarfStar (ds4) | CUDA text only on DGX Spark (Q2 SSD streaming) or two Sparks; pipeline execution not implemented for V4.1 | No discrete-card V4.1 path | None | [34] |

## Placement per engine

| Engine | Routed experts | Shared expert | Attention | KV cache | Engram tables | Minimum host RAM | More than one GPU |
|---|---|---|---|---|---|---|---|
| FreeToken `main` | Full pool in host RAM (pinned when the platform allows); GPU LRU slot cache in leftover VRAM; misses split between PCIe fetch and CPU execution (`--moe-strategy hybrid`) [5][6] | GPU, with the FP8 dense weights (inferred from "fp8 block-32 dense weights" on GPU [5]) | GPU, `dsv41_sparse` [3][5] | GPU, packed FP4/FP8, 890 B/token; under 1 GiB at 1M tokens (claimed) [5][8] | Two tables stream from the checkpoint shards on demand through `RowStore`; 6 GiB of table scales in host RAM; bounded pinned staging buffers; "keep them on a fast NVMe" [4][5] | About 275 GiB (269 GiB routed experts plus Engram scales), claimed by jason-fxz [8] | No: `--gpu` selects one device [6]; community TP=2 port PR #520 not merged [12] |
| KTransformers (community V4.1 build) | All 384 per layer in MXFP4 in host DRAM, computed by kt-kernel on the CPU; 5 most-used experts per layer on the GPUs in Marlin; prefill above a threshold streams experts to the GPUs [20] | Not stated | GPU (SGLang V4.1 tree) [20] | GPU, 1,048,576-token pool on 16 GB cards [20] | NVMe, read from the checkpoint shards through an adapter with a bounded RAM cache and an I/O pool; none in VRAM [20] | Not stated; ran on 512 GB; 328 of 337 GB host pages on 2 MB huge pages; the README also says "476 GB loaded and pinned" without reconciling the two numbers [20] | Yes, 2 GPUs; all-reduce staged through pinned host memory because the cards have no P2P [20] |
| llama.cpp PR #28696 | `-cmoe` (experts on CPU) or `-ot` patterns; `-lm mmap` "required for models larger than RAM" [21] | GPU with `-ngl 99` when `-ot` moves only expert tensors (inferred) | GPU with `-ngl 99` | GPU | `-ot "engram_embd.weight=CPU"`, read through the file mapping [21] | Not stated; mmap allows larger than RAM | Layer split (`-sm layer -ts`) [21] |
| ik_llama.cpp | `-ot exps=CPU` except a chosen number of layers on GPU (6 in the author's runs) [22][24] | GPU (inferred, as above) | GPU | GPU; f16 or q8_0; packed FP4 KV not in `main` [22][26] | Rows read with `get_rows` from the file mapping, with a row prefetch [24] | Ran Q3_K_M (323 GiB) on 251 GB RAM with `GGML_CUDA_NO_PINNED_WEIGHTS=1` because "283 GiB of pinned weights do not fit in 251 GB of RAM" [24] | Layer split `-sm layer -ts`; fails on 2x sm_120 with MXFP4 experts on CUDA [26] |
| fastllm | CPU, `--moe_device numa`; optional `--moe_cuda_cache 8g` GPU expert cache [30][31] | Not stated | GPU (BF16 MMA on SM80+) [30] | GPU; `--kv_cache_dtype` bf16 3,200 / fp8_e4m3 1,650 / fp4_e2m1 890 B/token [30] | Host RAM, two tables of 101.4 GB in FP8; disk-backed Engram is future work [30] | About 520 GB resident (claimed) [30] | Layer split `--device "{'cuda:0':1,'cuda:1':1}"` or `--tp 2` [30] |
| LvLLM | Host RAM across NUMA nodes; `LVLLM_GPU_RESIDENT_MOE_LAYERS` keeps chosen layers in VRAM [32] | Not stated | GPU | GPU | Not stated | "DeepSeek-V4.x peak ≈ 590 GB resident (≥ 640 GB advised)" [32] | TP2, TP4, mixed-architecture TP4 [32] |

## Measured and claimed numbers

| Engine | Hardware | Decode tok/s | Prefill / TTFT | Label | Source |
|---|---|---|---|---|---|
| FreeToken `main` (#603), hybrid, 4,188 expert slots, 5,572 KV pages | 1x RTX PRO 6000 Blackwell Server Edition 96 GiB, 249 GiB host RAM (PR text; issue #444 says 499 GiB), driver 595.91.07 | 40.52 / 40.68 (batch 1, CUDA graph, 128 output tokens, AIME25 prompts 0-2, greedy) | mean TTFT 5,295 ms | measured by jason-fxz | [4][8] |
| FreeToken `main`, bounded encoder replay (PR #657, unmerged) | rented 96 GB RTX PRO 6000, 1.4 TB RAM | not reported | 2.7k-token prompt after eviction: 6.9 s bounded vs 29.6 s exact | measured by void-mckenzie | [9] |
| FreeToken PR #460, NVFP4 checkpoint, 818-830 slots, 14 CPU-decode layers | 1x RTX 5090 32 GB, TR PRO 5965WX, 512 GiB host, WSL2 | about 4.3-4.4 (derived in the 2026-09-15 note from wall times) | API ready 169-178 s | measured by ArqAlice (smoke tests) | [3] |
| KTransformers community build | 2x RTX 5070 Ti 16 GB, 2x EPYC 7452, 512 GB DDR4-2666 | 27.6-28.0 (single stream, Japanese prose); 23.5 → 22.9 from depth 0 to 128k (greedy, English) | 576 tok/s at about 38k, 596 tok/s at about 114k, 406 tok/s for a 989,154-token prompt; cold launch 243 s | measured by 05yuki | [20] |
| ik_llama.cpp #2455, Q3_K_M, 6 expert layers on GPU | RTX A6000 + RTX 3090 (sm_86), TR PRO 5975WX, 251 GB | 20.4-20.7 (new prompts), 21.2 (Engram rows cached) | not reported | measured by midagedev | [24] |
| ik_llama.cpp + DSpark draft, `n_max` 3 | 32 cores, 251 GB, 2 GPUs, experts on CPU except 6 layers | 14.13 → 19.86 (60.1% acceptance) | not reported | measured by midagedev | [22] |
| ik_llama.cpp, all experts on CPU | 2x RTX PRO 6000 + 2x RTX 5090 + RTX 5070 Ti, EPYC 7C13, 512 GB | about 19, but output corrupt on longer prompts | not reported | measured by NordicGoose | [26] |
| llama.cpp PR #28696, Q2_K | DGX Spark (GB10, 128 GB) | 2.8 with GPU offload, 2.3 without | not reported | measured by vcruz305 | [21] |
| llama.cpp V4.1 branch | RTX A6000 + RTX 3090 | 18.6 / 19.8; 21.2 after rebase | not reported | measured by midagedev | [22][24] |
| fastllm #727, single card | 2x RTX 3090 Ti (one used), EPYC 7C13 (AVX2), 943 GB | 12.7-13.1 | 8k TTFT 11.7 s, 32k TTFT 44.6 s | measured by igerry | [30] |
| fastllm #727, layer split / TP2 | 2x RTX 3090 Ti | 12.5-12.8 / 9.3-9.5 | 8k TTFT 11.3 s | measured by igerry | [30] |
| fastllm #753 (open), single / TP2 / TP2 + 8g GPU expert cache | 2x RTX 3090 Ti (NVLink), EPYC 7C13, 943 GB | 16.75 / 15.92 / 21.27 (medians) | 32k prefill 1,018 / 1,263 tok/s | measured by igerry | [31] |
| LvLLM, plain / DSpark | 2x RTX 5060 Ti TP2 (sm_120), 2x EPYC 7642, 1 TiB | 25 / 32-37 | not reported | claimed (README) | [32] |
| vLLM 0.13 backport + EXL3 3.0 bpw (0xSero) | 1x RTX 3090, EPYC 7443P, 503 GiB | 19.3 / 24.0 / 26.6 at 1 / 2 / 4 streams | 690-790 tok/s from 8k to 261k | measured by the repository author | [33] |

KTransformers has no V4.1 measurement on one 96 GB or 32 GB Blackwell card. Its own V4-Flash (not V4.1) guide claims 20+ tok/s decode on one RTX 5090 with at least 200 GB host RAM, and 26.5 → 32.74 tok/s with MTP on 8x RTX 5090 [15].

## FreeToken

### PR #460 since 2026-09-15

- State: open, not merged; 25 commits; the only commit after 2026-09-15 is a merge of `main` on 2026-09-16 [2]
- 2026-09-15: minseoc03 reviewed the `OutputHead.forward` per-token GEMV loop, the `num_stages` change in `glm_dsa_sparse.py`, and Responses-API mixed-content handling [1]
- 2026-10-05: collaborator jason-fxz wrote that PR #603 adds official-checkpoint support and that #460 will be closed when #603 lands; #603 merged on 2026-10-07 and #460 was still open on 2026-10-16 [1][4]
- 2026-10-09 and 2026-10-10: void-mckenzie offered encoder SWA replay and opened PR #657 (open) [1][9]
- Unchanged limits of #460: eager execution only, no CUDA graphs, no MTP or speculative decoding, no multi-GPU [1]

### `main` after PR #603

- Checkpoint: `deepseek-ai/DeepSeek-V4.1-Flash` as shipped; the `main` model list names no NVFP4 V4.1 checkpoint [5]
- Requirements: Linux x86_64, driver r580+ (CUDA 13), CUDA 13 `nvcc` for JIT kernels; torch 2.14.1 / Triton 3.8 since PR #630 (2026-10-10) [7][11]. This host has driver 616.92, torch 2.14.1+cu130 and nvcc 13.2 [L6]
- CUDA graphs: used in the #603 decode benchmark; `--cuda-graph-max-bs` defaults to `--max-running-requests` [4][6]
- MTP and DSpark: "DSpark speculative decoding is not served" [5]; the roadmap lists "MTP / DFlash / Dspark" as planned, with spec decoding under MoE offload marked "Need to investigate" [12]
- Expert strategy: `ft bench bw --model dsv4.1-flash` measures PCIe and CPU bandwidth, then `--moe-strategy hybrid` splits misses; `--moe-cache-auto` sizes the slot pool after `--kv-reserve-tokens` [5][6]
- Engram: two disk-backed tables through `RowStore`; the docs state "two 98 GiB Engram tables" [5] while jason-fxz states 183 GiB for both [8]
- CPU executor formats: bf16, fp8_block, nvfp4, mxfp4 [6]; the instruction sets of the CPU executor are not documented (`ft bench bw` accepts `--isa`) [6]
- Kernel timing on H100 after the Triton 3.8 move: V4.1 indexer kernel 28-102% slower on 12 of 13 shapes, sparse attention 22-54% faster, ds_fp4 MoE decode 8-18% faster (measured by jason-fxz, synthetic inputs) [11]

### Pinned memory under WSL2

- FreeToken keeps the expert pool in pinned host memory and falls back to a pure-CPU expert path when the pool cannot be pinned (paper digest, `references/papers/[paper digest] FreeToken.md` line 12)
- `--moe-cpu-layers auto` exists "for Windows/WSL only, where CUDA pinned memory is capped"; it moves whole MoE layers to CPU decode [6]
- PR #233 (open since 2026-08-27) replaces the 40%-of-RAM pin-budget guess with a WSL2 probe (`cudaHostAlloc` in 256 MiB chunks, budget = 80% of the measured ceiling); on its test host (RTX 3090, 62.8 GiB RAM) the ceiling was 0.75-1.0 GiB; `FREETOKEN_PIN_BUDGET_GB` overrides the budget [10]
- Evidence from a similar WSL2 host: on the PR #460 RTX 5090 host (512 GiB, about 480 GiB WSL memory), 26 of 40 layers ran as GPU-offload layers with pinned banks and 14 as CPU-decode layers [3]. At 7.13 GiB per NVFP4 layer this is about 185 GiB pinned (estimate: 26 × 7.13 GiB)
- This host: 46.84 GiB in one allocation and 63.3 GiB of FreeToken banks are proven; the ceiling was not probed (`01-rig-survey.md` lines 12 and 133)

### Fit on this host, PRO 6000 alone (estimate)

| Item | Value | Label and derivation |
|---|---|---|
| One MXFP4 expert | 17.93 MiB (35,389,440 parameters × 4.25 bits) | estimate from `hidden_size` 5120 and `moe_intermediate_size` 2304 (2026-09-15 note); agrees with 6.7 GiB per 384-expert layer claimed in [8] |
| All 15,360 routed experts | 268.9 GiB | estimate; agrees with 269 GiB claimed [8] |
| Routed bytes per decode token | 4.51 GB (6 experts × 40 layers × 18.80 MB) | estimate; same figure as janit's estimate in [8] |
| Slots on a free 96 GiB PRO 6000 | about 4,188 (73.3 GiB, 27.3% of the pool) | measured on the Server Edition [4]; assumed equal on the Max-Q card |
| Slots if another process again holds 26,336 MiB | about 2,719 (17.7% of the pool) | estimate: 4,188 − 26,336 MiB / 17.93 MiB |
| Host RAM for FreeToken | about 275 GiB | claimed [8] |
| Host RAM left for Engram page cache | about 172 GiB of 183-196 GiB of tables | estimate: 447 GiB available [L2] − 275 GiB |
| Pinned memory needed for no CPU-decode layer | about 269 GiB | estimate; above anything proven on this host |

Decode ceilings from memory bandwidth alone (estimate). The miss bytes per token are (1 − h) × 4.51 GB, where h is the GPU slot hit rate. CPU expert bandwidth is taken as 109 GB/s (0.75 × 145 GB/s measured read [L3]; 0.75 is the CPU-MoE to STREAM ratio janit measured on EPYC Rome [8]). Hybrid bandwidth is taken as 146 GB/s (0.88 × (109 + 56.7 GB/s pinned PCIe [L4]); 0.88 is janit's measured overlap efficiency [8]). The ceilings exclude GPU attention, dense layers and Engram reads.

| GPU slot hit rate h | CPU only (109 GB/s) | Hybrid (146 GB/s) |
|---|---|---|
| 0 | 24.2 tok/s | 32.4 tok/s |
| 0.3 | 34.5 tok/s | 46.2 tok/s |
| 0.5 | 48.3 tok/s | 64.7 tok/s |

- If the WSL2 pin ceiling on this host is at least about 269 GiB, then FreeToken can run all 40 layers as offload/hybrid layers, and the #603 figure (40.5 tok/s) is the reference
- If the ceiling is lower, then `--moe-cpu-layers auto` moves layers to CPU decode, and decode moves toward the CPU-only column
- If Engram rows miss the page cache, then each miss reads the Hyper-V virtual disk; its random-read latency is unmeasured [L5]

## KTransformers

- Upstream status: no V4.1 support, document or release entry; the update list ends at V4-Flash LoRA (2026-10-15) [14]. Issue #2213 (opened 2026-09-21) has one contributor reply and no maintainer reply [17]
- Upstreamed pieces from the community V4.1 work: kt-kernel PR #2205 (permute MXFP4 activations once per expert, merged 2026-09-14) and PR #2209 (pre-permuted activations only for prefill-sized inputs, merged 2026-09-17); PR #2246 (safetensors expert loading, open) and issue #2227 (borrowed prefill, open, no maintainer reply) [18][19]
- Community build: SGLang `dsv4.1` tree at 1aa0e962 plus `sglang-dsv41-tree-20261007.patch`, kt-kernel at 95009ea, 18 listed changes, launched through `tools/start-dsv41-engram-nvme.sh` with environment variables [20]
- Speculative decoding: not used; the build author states it "pays badly while the CPU expert path costs per row" [20]
- CUDA graphs: used for decode and for streamed-prefill groups [20]
- Host settings the build uses: `shmem_enabled` advise, THP defrag defer, `vm.min_free_kbytes = 8388608` [20]; these need write access to `/sys` and `sysctl`, which was not tested in this container; THP `enabled` is `madvise` here [L2]
- GPU support of the PyPI kt-kernel wheel: SM 80, 86, 89, 90; sm_120 needs a source build [16]. The V4-Flash guide validates one RTX 5090 (SM_120) with `FLASHINFER_CUDA_ARCH_LIST=12.0a` [15]

### CPU expert kernels and instruction sets

| kt-method | Required instruction set | This CPU (7975WX) | Source |
|---|---|---|---|
| `AMXINT4`, `AMXINT8` | AMX (Intel Sapphire Rapids and later) | not usable: no AMX [L1] | [16] |
| `RAWINT4` | AVX512F + AVX512BW | usable | [16] |
| `FP8`, `FP8_PERCHANNEL` | AVX512F + BW + BF16 + VBMI; Zen 4+ listed | usable | [16] |
| `BF16` | AVX512F + BW + BF16; Zen 4+ listed | usable | [16] |
| `LLAMAFILE` | AVX2 | usable | [16] |
| `MXFP4` (V4 and V4.1 experts) | AVX2 + FMA required; "AVX512 or AMX improves throughput" | usable; the V4.1 community build ran the AVX2 fast path on Zen 2 | [15][20] |

### GPU attention path

- V4-Flash guide: `--attention-backend flashinfer`; NSA sparse MLA uses a Triton fallback on consumer GPUs (SM_120, SM_89, SM_86); the indexer uses tilelang on non-Hopper GPUs [15]
- V4.1 community build: attention on the GPUs in the SGLang V4.1 tree, split-K FP8 GEMM tiling for M ≤ 16, the indexer scored in 512-row slices to fit 16 GB cards, hot experts in Marlin because the CUTLASS MXFP8 × MXFP4 path returned too-small results for outlier tokens [20]

## llama.cpp

- PR #28696 "model : add DeepSeek V4.1 (DeepseekV41ForCausalLM)": open; title changed from "convert" to "model" on 2026-09-22; covers conversion, `src/models/deepseek41.cpp` (sparse attention, Engram lookup) and the chat template; ggerganov, CISC and pwilkin are requested reviewers; 2 approving reviews required [21]
- Not mapped: MTP head and vision tower (2026-09-28 status) [21]
- GGUF sizes from the PR (measured file sizes): Q8_0 473.1 GiB, Q3_K_M 323.4 GiB (9 shards), Q2_K 246.3 GiB (7 shards); Engram is about 41% of the Q8_0 file [21]
- Open correctness work: a top-k reuse fix for compressed layers (+12/−4 patch, CPU-only test, 2026-09-28); a CUDA illegal memory access in the ggml `MUL_MAT_ID` path fixed on master in #29953, reported with 4x RTX 3090 and the flags `-ngl 999 -ts 19.5,21.5,0,0 -ot <8 expert layers on GPU, rest CPU> -c 327680 -fa on -sm layer` [21]
- No V4.1 measurement on sm_120 hardware was found [21]

## ik_llama.cpp

- Merged: #2455 architecture, loader, graph, cache and Engram row prefetch (2026-09-21, a761619); #2512 separate-arch V4.1 graph (2026-09-26); #2522 DSpark draft loading (2026-09-25); #2523 compressed-mask recompute fix; #2545 vision (2026-09-28); #2601 compressed-stream state in sequence state (2026-10-06) [24][25][28]
- Not implemented in #2455: MTP graph, quantizer exemption for Engram gate scales; batches that place one token in several sequences assert [24]
- DSpark usage: `-md DeepSeek-V4.1-Flash-DSpark.gguf -ngld 99 --spec-type dspark:n_max=3`; acceptance 59.1-62.8% at `n_max` 3 and about 41% at `n_max` 5 (measured by midagedev, Q3_K_M target) [25]
- Open issue #2519 (2026-09-23): with MXFP4 routed experts on sm_120 CUDA devices (2x RTX PRO 6000, 2x RTX 5090, RTX 5070 Ti), all-NaN logits or `illegal memory access`; the all-experts-on-CPU setup also produced garbage on longer prompts; a proposed dependency-edge fix in `build_deepseek4.cpp` is not submitted as a PR; the maintainer has no sm_120 hardware [26]
- Open issue #2683 (2026-10-15): context loss in long agentic sessions, "especially over ~200k" tokens; maintainer: "most likely a numerical precision problem" [27]
- Closed issue #2611: run-time repack (`-rtr`) corrupted V4.1 output [28]

## fastllm

- PR #727 (merged 2026-09-13, fd873f3) adds `DeepSeekV41Model`: text, images, batched decode, prefix cache, DSML tool calls, DSpark, OpenAI-compatible server [30]
- DSpark: implemented, "no measurable speedup on the real model"; CUDA graph: implemented for single-token decode, disabled under layer split, no gain found [30]
- CPU kernel: an AVX2 fused NVFP4 block-32 GEMM was added for the AVX2-only EPYC 7C13; AVX-512 and AMX are not mentioned [29][30]
- Launch (single card): `ftllm server $MODEL --device cuda --moe_device numa --dtype float16 --chunked_prefill_size 4096 -t <physical cores> --model_name v41 --port 8080` [30]
- GPU VRAM: about 15 GB on one card, 7-8 GB per card with layer split, 9-11 GB per card with TP [30]
- Limits: NUMA MoE switches validated only on a 6-layer mock model; multi-GPU output not bit-identical to single-GPU; TP decode 0.72x single card; disk-backed experts and Engram, hot-expert VRAM cache and chunk-level prefill pipelining are future work [30]
- PR #753 (open): 384-expert routing exceeds the 256-expert limit of the CUDA routing kernel and runs on the CPU; the PR parallelises it by token [31]
- Fit on this host: about 520 GB resident (claimed [30]) against 447-449 GiB (480-482 GB) available [L2] → does not fit (estimate)

## LvLLM

- vLLM (base commit 71888f507a) plus the `lk_moe` MoE engine; Apache-2.0; the `lk-moe` PyPI package is listed under a proprietary license [32]
- V4.1 row: SM80/86/89 "new", SM90/100 "native", SM120 "fixed" ("upstream path corrected by this Lvllm release"; the bundled FlashInfer wheel carries "the SM120 sparse-MLA fix"); spec decoding "dspark" [32]
- CPU: "x86 AVX2+"; AVX-512 and AMX not mentioned [32]
- Fit on this host: "DeepSeek-V4.x peak ≈ 590 GB resident (≥ 640 GB advised)" (claimed [32]) against 540.3 GB total [L2] → does not fit

## Other hybrid or offload projects

| Project | What it is | Relevance to this host | Source |
|---|---|---|---|
| 0xSero / sybil-solutions `dsv41-flash-offload` | vLLM 0.13 backport + `vllm_exl3` plugin, EXL3 3.0 bpw; all 15,360 routed experts in 190.5 GiB pinned host RAM, VRAM mirror cache, AVX2 CPU tier, Engram (about 203 GB) memory-mapped from NVMe; minimum host RAM 256 GiB | Single GPU, sm_86 only; Docker run needs `--shm-size 8g`, `IPC_LOCK`, unlimited memlock | [33] |
| DwarfStar (ds4) | GGUF engine; Engram rows always read from the file; V4.1 CUDA only on DGX Spark | No discrete-card V4.1 path; pipeline execution not implemented | [34] |
| ds41rt | Official checkpoint on 1-2 RTX PRO 6000 coordinators plus four DGX Spark expert workers over RoCE; dSpark; 146.12 tok/s code decode with 1 RTX (measured by the author) | Needs four DGX Spark hosts; no host-RAM CPU expert mode | [35] |
| dbirks/home-k8s #127 | Plan for vLLM with NVMe expert and Engram streaming on 1x RTX PRO 6000 with about 48 GB node RAM; no measurement on that node | Plan only | [36] |
| SGLang (upstream) | V4.1 served from nightly images; Engram host table via `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`; no CPU expert offload on the page | GPU-only engine; covered by the GPU-engine report | [37] |

## Two cards: PRO 6000 + PRO 5000

| Engine | Multi-GPU mode | Cross-card traffic per decode token | Status for this pair under WSL2 |
|---|---|---|---|
| FreeToken | none upstream | - | PRO 5000 unused [6][12] |
| KTransformers community build | all-reduce across ranks, staged through pinned host memory | about 80 all-reduces (attention and MoE output in 40 layers); at the 74 us WSL2 floor at least 5.9 ms per token (estimate from L9) | Unmeasured under WSL2; NCCL here needs the E23 environment variables and a 4 GiB `/dev/shm` remount [L2][L9]; the community build replaced the all-reduce with its own host-staged path [20] |
| ik_llama.cpp | layer split `-sm layer -ts` | one hidden-state vector between cards | Blocked: #2519 reports NaN / illegal memory access on 2x sm_120 [26] |
| llama.cpp PR #28696 | layer split `-sm layer -ts` | one hidden-state vector | PR unmerged; no sm_120 V4.1 data [21] |
| fastllm | layer split or `--tp 2` | layer split: one vector | Layer split measured 12.5-12.8 vs 12.7-13.1 tok/s single card on 2x 3090 Ti (it halves VRAM per card, not time) [30]; blocked here by host RAM |
| LvLLM | TP2 / TP4, mixed architectures | all-reduce | Blocked here by host RAM [32] |

- The PRO 5000 has 71.7 GiB; with 917 MiB in use and 2 GiB kept for the display, about 68.8 GiB is usable (estimate from L6)
- Its pinned host-to-device rate is 28.8 GB/s (x8), half the PRO 6000 rate, which matters for any engine that streams experts over PCIe to it [01-rig-survey.md line 8]

## Corrections to the 2026-09-15 note

| 2026-09-15 statement | Correction on 2026-10-16 | Source |
|---|---|---|
| "The one documented path ... is FreeToken PR #460, which is unmerged" | FreeToken `main` serves V4.1 since PR #603 (merged 2026-10-07) on the official checkpoint; #460 is superseded | [1][4] |
| FreeToken: "eager execution only, no CUDA graphs" | True for #460 only; #603 benchmarks decode with CUDA graphs | [4] |
| FreeToken layout: 285.04 GiB NVFP4 expert banks + 97.28 GiB FP4 Engram in page cache = 382.32 GiB host | Official checkpoint on `main`: about 269 GiB MXFP4 experts + 6 GiB Engram scales in host RAM (about 275 GiB claimed); Engram tables stream from disk | [5][8] |
| FreeToken validated only on a 32 GB RTX 5090 | Also measured by the maintainer on a 96 GiB RTX PRO 6000 Server Edition: 40.5 tok/s | [4] |
| KTransformers: "No V4.1 issue or PR" | Issue #2213 opened 2026-09-21 (after the note); a community KT-based build exists; no upstream support | [17][20] |
| llama.cpp PR #28696 "adds conversion only" | The PR also carries the runtime graph and chat template (title "model : add ..." since 2026-09-22); still unmerged | [21] |
| ik_llama.cpp and fastllm not listed | ik_llama.cpp merged V4.1 (2026-09-21) and DSpark drafts; fastllm merged V4.1 on 2026-09-13, before the note | [24][25][30] |
| Pinned budget: "largest pinned host allocation achieved so far 63.3 GiB" | 63.3 GiB is the FreeToken expert-bank size held without a pinned-memory error; the largest single pinned allocation proven is 46.84 GiB (Strata); a similar WSL2 host pinned about 185 GiB for #460 (estimate) | [3]; `01-rig-survey.md` lines 12 and 133 |
| "RTX PRO 5000 72 GB (not yet installed)" | Installed: index 2, 73,415 MiB, PCIe Gen5 x8 | [L6] |

## Open questions

1. WSL2 pinned-memory ceiling on this host between 46.84 GiB (proven) and the about 269 GiB FreeToken needs for zero CPU-decode layers
2. FreeToken `main` decode rate on the Max-Q PRO 6000 (300 W) under WSL2, compared with the 40.5 tok/s Server Edition figure
3. Whether FreeToken's CPU executor has AVX-512 kernels (the `--isa` option of `ft bench bw` suggests ISA variants; not documented)
4. Random-read latency of the Hyper-V virtual disk for Engram rows that miss the page cache
5. Whether ik_llama.cpp fixes #2519 (sm_120 MXFP4 experts) and #2683 (long-context loss)
6. Whether KTransformers upstreams V4.1, and whether its SGLang tree runs under WSL2 with two cards and no P2P
7. Whether FreeToken PR #520 (community TP=2) or a layer-split mode reaches `main`

## Sources

All read on 2026-10-16. GitHub pages were read through WebFetch summaries; FreeToken `docs/models.md`, `docs/cli.md`, `docs/install.md` and the PR #460 branch document were downloaded raw and read in full.

1. FreeToken PR #460 - https://github.com/FlashML-org/FreeToken/pull/460
2. FreeToken PR #460 commits - https://github.com/FlashML-org/FreeToken/pull/460/commits
3. FreeToken PR #460 branch, `docs/deepseek-v41.md` - https://raw.githubusercontent.com/ArqAlice/FreeToken/feat/deepseek-v4_1-flash/docs/deepseek-v41.md
4. FreeToken PR #603, support text and vision serving - https://github.com/FlashML-org/FreeToken/pull/603
5. FreeToken `docs/models.md` (main) - https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/models.md
6. FreeToken `docs/cli.md` (main) - https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/cli.md
7. FreeToken `docs/install.md` (main) - https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/install.md
8. FreeToken issue #444, V4.1 Flash request and maintainer requirements - https://github.com/FlashML-org/FreeToken/issues/444
9. FreeToken PR #657, bounded encoder SWA replay - https://github.com/FlashML-org/FreeToken/pull/657
10. FreeToken PR #233, WSL pin budget probe - https://github.com/FlashML-org/FreeToken/pull/233
11. FreeToken issue #629, torch 2.14.1 / Triton 3.8 upgrade - https://github.com/FlashML-org/FreeToken/issues/629
12. FreeToken roadmap issue #79 - https://github.com/FlashML-org/FreeToken/issues/79
13. FreeToken V4.1 pull-request search - https://github.com/FlashML-org/FreeToken/pulls?q=deepseek+v4.1+OR+dsv41+OR+v41
14. KTransformers README - https://github.com/kvcache-ai/ktransformers
15. KTransformers DeepSeek-V4-Flash guide - https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/DeepSeek-V4-Flash.md
16. kt-kernel README - https://github.com/kvcache-ai/ktransformers/tree/main/kt-kernel
17. KTransformers issue #2213 - https://github.com/kvcache-ai/ktransformers/issues/2213
18. KTransformers issue #2227, borrowed prefill - https://github.com/kvcache-ai/ktransformers/issues/2227
19. KTransformers V4.1 issue and PR search - https://github.com/kvcache-ai/ktransformers/issues?q=V4.1
20. 05yuki, DeepSeek V4.1-Flash on dual EPYC 7452 + 2x RTX 5070 Ti - https://github.com/05yuki/dsv41-flash-dual-epyc
21. llama.cpp PR #28696 (both parts of the page) - https://github.com/ggml-org/llama.cpp/pull/28696
22. ik_llama.cpp issue #2438 - https://github.com/ikawrakow/ik_llama.cpp/issues/2438
23. ik_llama.cpp PR #2449 (closed draft) - https://github.com/ikawrakow/ik_llama.cpp/pull/2449
24. ik_llama.cpp PR #2455 - https://github.com/ikawrakow/ik_llama.cpp/pull/2455
25. ik_llama.cpp PR #2522 - https://github.com/ikawrakow/ik_llama.cpp/pull/2522
26. ik_llama.cpp issue #2519 - https://github.com/ikawrakow/ik_llama.cpp/issues/2519
27. ik_llama.cpp issue #2683 - https://github.com/ikawrakow/ik_llama.cpp/issues/2683
28. ik_llama.cpp V4.1 issue and PR search - https://github.com/ikawrakow/ik_llama.cpp/issues?q=deepseek41+OR+%22V4.1%22
29. fastllm README - https://github.com/ztxz16/fastllm
30. fastllm PR #727 - https://github.com/ztxz16/fastllm/pull/727
31. fastllm PR #753 - https://github.com/ztxz16/fastllm/pull/753
32. LvLLM README - https://github.com/guqiong96/Lvllm
33. 0xSero `dsv41-flash-offload` - https://github.com/0xSero/dsv41-flash-offload
34. DwarfStar model guide - https://github.com/antirez/ds4/blob/main/docs/MODELS.md
35. ds41rt - https://github.com/tpurtell/ds41rt
36. dbirks/home-k8s issue #127 - https://github.com/dbirks/home-k8s/issues/127
37. SGLang DeepSeek V4.1 cookbook - https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1

Project files: `references/[research] DeepSeek V4.1 Flash.md`, `reports/research/deepseek-v41/01-rig-survey.md`, `docs/recipes/r11-qwen38-flash-next-freetoken.md`, `references/papers/[paper digest] FreeToken.md`, `docs/experiments/quantized-inference-experiments.md`.

<!-- complete -->
