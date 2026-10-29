# DeepSeek V4.1 Flash - adversarial check of shortlist entry 4

Research step 04 of the DeepSeek V4.1 Flash workflow, dated 2026-10-16. It tries to refute shortlist entry 4 of `03-fit-analysis.md`: ik_llama.cpp with the 323.4 GiB Q3_K_M GGUF, a layer split across the RTX PRO 6000 and the RTX PRO 5000, and the remaining routed experts plus the Engram tables in host RAM through mmap. No engine was installed, downloaded or started. The new local work is a read of the tensor tables of all nine Q3_K_M shards over HTTP range requests (header bytes only), a recomputation of the decode arithmetic from those bytes, and one snapshot of the host state.

Number labels: **measured** (by whom, on which hardware), **claimed** (stated by a source without a published method), **estimate** (derived here; the arithmetic is in the logs). Web sources W1-W19 were read on 2026-10-16; local sources L1-L10. Both lists are at the end.

## Verdict: weakened

- The decode arithmetic reproduces. Exact header bytes give 22.5 tok/s central (17.0-33.2) against the entry's 22.2 (16.8-32.7), and 19.9 against 19.6 for the 9+9 plan (estimate) [L6]
- The CPU expert term is 62-75% of the time of every token, so the estimate rests on one number that has never been measured: the ik_llama.cpp CPU expert rate on this host. The 22.2 tok/s central figure needs 50-81 GB/s [L6]
- The checkpoint claim holds. The vcruz305 Q3_K_M (347,271,472,288 B = 323.42 GiB) is the file behind every published ik_llama.cpp V4.1 measurement [W3][W16]
- The sm_120 risk is larger than the entry states. A root-cause analysis posted on #2519 on 2026-10-15 attributes the NaN logits to a CUDA read-before-write race that appears when the graph is split across backends with `--split-mode layer` and CPU experts. That is the placement of this entry, and the analysis does not tie the race to MXFP4. The fix exists only as a comment, and ik_llama.cpp `main` contains none of its dependency edges [W1][W14]
- No published V4.1 run of ik_llama.cpp on an sm_120 card produced correct output beyond a few dozen tokens with any part of the model on CUDA, and no V4.1 run of ik_llama.cpp under WSL2 was found [W1][W15]
- The 13+9 placement meets the 90% fill rule only while both cards are free of other projects' memory. At 18:53 another project held 25.7 GiB of the PRO 6000 [L1]. At 20:04 the PRO 6000 was empty, and the PRO 5000 held 5,920 MiB at 99% utilisation, with a Blender render of another project as the only GPU process visible from WSL [L7]
- Of the five claims to check, one is confirmed, one is confirmed in arithmetic for empty cards only, and three are not confirmed
- The relayed request "no 2bit" removes ranks 1 and 5 of the shortlist (2-bit experts). Entry 4 then becomes the only remaining shortlist entry that splits layers across both cards. This raises the importance of the corrections below. It does not change their content

## The five claims

| # | Claim | Finding | Status | Source |
|---|---|---|---|---|
| 1 | K-quant experts on CUDA sm_120 give the same perplexity as the CPU path | No such measurement exists. Every V4.1 perplexity published for ik_llama.cpp comes from a CPU-only run: 2.2355 ± 0.0626 (wikitext-2, 4 chunks of 2,048, midagedev, Threadripper PRO 5975WX) and 1.9027 → 1.8989 (#2507, CPU). The only V4.1 reports on sm_120 are failures (#2519). Type-specific CUDA MoE failures on sm_120 exist for other types: IQ1_S experts produce garbage in both ik_llama.cpp and mainline (#2525, open), and MXFP4 experts produce an invalid-argument abort that depends on the placement (#2484, open) | Not confirmed | W1, W3, W6, W8, W9 |
| 2 | The vcruz305 Q3_K_M file loads in ik_llama.cpp, or midagedev's recipe can be reproduced | Confirmed for loading. midagedev wrote that "every number in the PR is that file". ikawrakow keeps the same Q3_K_M. Later PRs on `main` report perplexity on a Q3_K_M (2.4245 → 2.4428 cited in #2594). midagedev used vcruz305's file and did not publish a recipe of his own, so the second branch of the claim does not exist. The first shard carries all five `deepseek41.engram.*` constant keys that the ik_llama.cpp loader requires | Confirmed (on sm_86 GPUs and on CPU) | W3, W5, W7, W16, W18 |
| 3 | CPU expert throughput with ik_llama.cpp on this host is 50-86 GB/s | 50 GB/s was measured on this host with mainline llama.cpp, gpt-oss-120b MXFP4 and the PRO 4000 (E24-H83). 86 GB/s is a back-solve of midagedev's run on another host, with all non-GPU time counted as CPU time. With header bytes it gives 85-87 GB/s at O = 0 ms and 92-94 GB/s at O = 3 ms. No ik_llama.cpp CPU MoE measurement exists for this host. The host load average was 22.5 at 18:53 and 27.2 at 20:04 on 64 logical CPUs, and at 20:04 a Blender process of another project used 163% CPU | Not confirmed | L1, L6, L7, L8 |
| 4 | 13 + 9 layers of 6.01 GiB fit under 90% fill with 4 GiB of buffers and KV per card | Header bytes give 5.999 GiB per layer for layers 2-39 and 6.526 GiB for layers 0-1. Plan B fills the PRO 6000 to 84.6 GiB (88.5%) and the PRO 5000 to 62.8 GiB (87.6%), the latter including the 2 GiB display reserve and 0.9 GiB already in use (estimate). No source gives the size of the ik_llama.cpp V4.1 compute buffer, so the 3 GiB buffer and 1 GiB KV per card are assumptions. With 25.7 GiB of another project on the PRO 6000, 9 layers fit only if layers 0-1 stay on the CPU (89.2%). With 5,920 MiB of another project on the PRO 5000, 9 layers reach 94.4% and only 8 fit (86.1%) | Confirmed in arithmetic for empty cards; not met at either observed state | L4, L6, L7 |
| 5 | The Engram Q3_K tables (78.8 GiB) stay page-cached after warm-up | ik_llama.cpp reads Engram rows with `get_rows` from the file mapping and prefetches only the rows that a token is about to read [W3]. A warm-up therefore caches only the pages it touches. Full residency needs an explicit read of shards 2 and 5, which hold the two `engram_embd` tables (84.48 GB of their 87.17 GB): about 20-26 s at the measured 3.3-4.2 GB/s (estimate). At 20:04, 444.3 GiB of host memory was available and the page cache held 369.1 GiB, so residency is possible but other projects can evict the pages. midagedev's data bound the cost of cold rows: 20.41-20.73 tok/s on new prompts against 21.21-21.22 tok/s with the rows cached, on a 251 GB host that could not keep most of the Engram table resident | Not confirmed as worded; the decode estimate does not depend on it | W3, L1, L4, L7 |

## Engine support for sm_120, this checkpoint and this placement under WSL2

| Requirement | Evidence | Status | Source |
|---|---|---|---|
| Build for sm_120 | The default CUDA architecture list of ik_llama.cpp stopped at sm_80 in July 2026, so `-DCMAKE_CUDA_ARCHITECTURES=120` is required. Builds with it are reported in #2519 (Ubuntu), #2525 (Windows), #1909 (WSL2) and in E18-H58 on this host (commit `84f7631`, 2026-07-02) | Confirmed | W1, W9, W10, L8 |
| Run on sm_120 under WSL2 on this host | E18-H58: Qwen2.5-7B Q4_K_M, dense, on the PRO 4000, 115.3 tok/s decode (measured by this project, build of 2026-07-02, before V4.1 support) | Confirmed for a dense model and an old build only | L8 |
| V4.1 on sm_120 | #2519 (open): MXFP4 experts on CUDA give all-NaN logits or an illegal memory access; all experts on the CPU with attention on 2x RTX PRO 6000 give garbage beyond a few dozen tokens (both on Ubuntu with an EPYC 7C13 and the vcruz305 Q8_0 file) | Failing | W1 |
| Cause of the NaN | VanceVagell, 2026-10-15: the writes to the KV and compressed caches (`ggml_set_rows`) and their reads (`ggml_view_*` of the same cache) have no dependency edge in the graph. The scheduler can reorder them when the graph is split across backends with `--split-mode layer` and `-ot "exps=CPU"`. The trigger is the first token of a batch that starts at a checkpoint and `kv cache rm` boundary, observed at n_kv 42k-155k. It does not reproduce on the CPU only. The fix passes each write result into its read | Applies to this placement for any expert type | W1 |
| Fix status | Posted as a diff in a comment, not as a PR. None of the ik_llama.cpp PRs created from 2026-10-14 to 2026-10-16 carries it. `src/graphs/build_deepseek4.cpp` on `main` contains no `lid_write`, `comp_write` or `csa_k_writes` edge | Not merged | W14, W15 |
| V4 graph (shared with V4.1) on sm_120 | PR #2584 (merged 2026-10-05): V4 Flash IQ2_KS with all layers on an RTX 5090, an RTX 3080 and one RPC device under Windows, wikitext-2 perplexity 4.114 at 8,192 context, no correctness problem reported. This covers V4, not V4.1, and not a CPU-expert split | Partial evidence only | W12 |
| CPU-side weights larger than the pin budget | With `-ot` overrides, ik_llama.cpp copies the CPU-side weights into pinned memory by default. `GGML_CUDA_NO_PINNED_WEIGHTS=1` (PR #2444, merged 2026-09-15) keeps them memory-mapped and keeps the staging buffers pinned. This placement needs it: 187-211 GiB of CPU-side weights against 46.84 GiB of pinned memory proven on this host | Available | W4, L1 |
| WSL2 and the 6xx driver | #1909 (open): llama-server aborts with "munmap_chunk(): invalid pointer" under WSL2 on driver 610.47 (RTX 5070 Ti, sm_120), works on 596.49, and fails again on 610.62 after restarts. No report covers 616.92. Strata, an engine built on llama.cpp/ggml, served on the PRO 6000 of this host on driver 616.92 on 2026-10-16 | Unknown for ik_llama.cpp on 616.92 | W10, L9 |
| In-place RoPE with pinning off | PR #2594 (open): with `GGML_CUDA_NO_PINNED=1` and `-ngl 0` or `-ngl 1`, an in-place RoPE on CUDA writes into host memory and causes an illegal memory access. `main` still calls `ggml_rope_ext_inplace` in 13 places in the DeepSeek graph | The reported trigger (all pinning off, `-ngl 0/1`) differs from this entry (`-ngl 99`, `GGML_CUDA_NO_PINNED_WEIGHTS=1`) | W7, W14 |
| Index keys | PR #2507 (open): `main` projects the index keys from the latent after RoPE, while the reference projects the latent before RoPE; the index-key projection differs by 11-101% on layers 2, 8, 14 and 20; perplexity 1.9027 → 1.8989 at 2,048 context, CPU | Known deviation from the reference, untested at long context | W6 |
| Long context | Issue #2683 (open): loss of earlier context in agentic sessions, "especially over ~200k" tokens, with no error; maintainer: "most likely a numerical precision problem" | Open | W2 |

## Checkpoint

| Item | Value | Label | Source |
|---|---|---|---|
| Q3_K_M files | 9 shards, 347,271,472,288 B = 347.27 GB = 323.42 GiB; repository last modified 2026-09-12; the llama.cpp PR #28696 table and the model card give 347,270,954,112 B (323.4 GiB) | measured file sizes (Hugging Face API); claimed (PR table, model card) | W16, W17, W19 |
| Tensor bytes | 347,265,635,740 B in total: routed experts 240.996 GiB, Engram 78.806 GiB (tables 78.681 GiB, projections 0.126 GiB), non-expert layer weights 2.843 GiB, output head (Q6_K) 0.506 GiB, token embedding (Q3_K) 0.265 GiB; per shard, file size − header − tensor bytes = 16-280 B of alignment padding | measured from the shard headers | L4, L5 |
| Expert types | gate and up Q3_K in all 40 layers; down Q5_K in layers 0-1 and Q4_K in layers 2-39 | measured from the headers | L4 |
| Size of one expert | 18.248 MB (layers 0-1), 16.773 MB (layers 2-39); the entry used 16.81 MB for all layers | measured from the headers | L4 |
| Origin of the experts | "The routed experts arrive as MXFP4 at 4.25 bpw"; "Q3_K_M already lands at 0.684 of the Q8_0 staging file", so the experts are quantised twice (FP4 → Q3_K/Q4_K/Q5_K) | claimed by vcruz305 | W17 |
| Quality | No KL divergence against the official checkpoint is published for any vcruz305 file. The published perplexities come from CPU-only runs without an official-checkpoint baseline on the same protocol. The ik_llama.cpp perplexity tool runs in KLD mode on V4.1 (PR #2513), so the measurement is possible | measured (perplexity values by their authors) | W3, W6, W13, W17 |
| Self-conversion | The ik_llama.cpp converter supports V4.1 since PR #2506 (merged 2026-09-23): the official 510 GB checkpoint becomes a 508 GB Q8_0 GGUF, and `llama-quantize` then produces the Q3_K_M. Free disk space was 1,339,147,427,840 B at 20:04. The official checkpoint, the Q8_0 file and the Q3_K_M together take 510.3 + 508.0 + 347.3 = 1,365.6 GB, which exceeds it. If the official checkpoint is deleted after the conversion, the peak is about 1,018 GB | claimed (#2506); measured (`df -B1`); estimate (sums) | W5, L7 |

## Bandwidth arithmetic, recomputed

Method as in the entry: the time per token is the sum of each tier's bytes divided by that tier's rate, plus the non-bandwidth time O. The rates are the fit analysis's tiers [L2], which come from the rig survey and earlier rounds of this project [L1][L8]. The bytes per token come from the shard headers [L4][L5]. Script and output: [L6].

### Bytes read per decode token

| Component | Bytes per token (measured header bytes) | Entry | Source |
|---|---:|---:|---|
| Non-expert layer weights (attention, indexer, compressor, shared expert, router, norms) | 3.053 GB | | L4 |
| Engram projections (`engram_wkv`, layers 1 and 14) | 0.135 GB | | L5 |
| Output head | 0.543 GB | | L5 |
| Dense total | 3.731 GB | about 4.2 GB | |
| Routed experts, one layer, 6 experts | 100.64 MB (layers 2-39), 109.49 MB (layers 0-1) | 100.8 MB | L4 |
| Routed experts, 40 layers | 4.043 GB | 4.034 GB | L4 |

### Rates

| Tier | Low | High | Basis | Check against the rig survey |
|---|---:|---:|---|---|
| PRO 6000 VRAM | 654 GB/s | 1,150 GB/s | measured by this project on this card: gpt-oss-120b MoE in llama.cpp (E24-H81), 72B Q4_K_M dense (E22-H73) [L2] | unchanged |
| PRO 5000 VRAM | 490.5 GB/s | 862.5 GB/s | estimate: PRO 6000 rates × 1,344 / 1,792 (published bandwidth) [L2] | The survey's device-to-device copy measured 1,055 GB/s on the PRO 5000 and 1,093 GB/s on the PRO 6000, a ratio of 0.97, with the PRO 6000 under 43-46% load from another source at the time [L1]. At ratio 0.97 the low-set time of plan B falls from 58.9 to 57.5 ms [L6] |
| CPU experts from host RAM | 50 GB/s | 86 GB/s | see claim 3 | The survey measured a host read of 149.6 GB/s best and 135.9 GB/s median at 32 threads [L1]: 50 GB/s is 33-37% of that, 86 GB/s is 57-63%. The load during that measurement was not recorded |
| O, non-bandwidth time | 12 ms | 3 ms | fit analysis [L2] | The 86 GB/s back-solve already counts midagedev's O as CPU time, so the high set counts O twice. With O = 0 the high value of plan B is 36.9 tok/s instead of 33.2 [L6] |
| PCIe | not used in decode | | CPU-placed experts are computed on the CPU, as in midagedev's run with "the experts of six layers on the cards and the rest on the CPU" [W3] | The measured copy rates (44.1-56.7 GB/s on the PRO 6000, 27.6-28.8 GB/s on the PRO 5000) affect startup only [L1] |

### Plans and decode estimates

| Plan | GPU expert layers (PRO 6000 + PRO 5000) | CPU expert layers | PRO 6000 fill | PRO 5000 fill | Host mmap | Low | High | Central | Entry |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| B, both cards free | 13 + 9 | 18 | 84.6 GiB, 88.5% | 62.8 GiB, 87.6% | 186.9 GiB | 17.0 | 33.2 | 22.5 | 22.2 |
| B', 25.7 GiB of another project on the PRO 6000 (state at 18:53) | 9 + 9 | 22 | 86.3 GiB, 90.3%, with layers 0-1 on the GPU; 85.3 GiB, 89.2%, with layers 0-1 on the CPU | 62.8 GiB, 87.6% | 210.9 GiB | 15.1 | 29.0 | 19.9 | 19.6 |
| Bn, 5,920 MiB of another project on the PRO 5000 at 99% utilisation (state at 20:04) | 13 + 8 | 19 | 84.6 GiB, 88.5% | 61.7 GiB, 86.1% | 192.9 GiB | 16.5 | 32.1 | 21.8 | - |
| B6, PRO 6000 alone | 12 | 28 | 80.5 GiB, 84.2% | idle | 246.9 GiB | 13.2 | 25.0 | 17.2 | 17.1 |

Decode values in tok/s, all estimates, computed with the experts of layers 0-1 on the PRO 6000; moving them to the CPU (plan B') adds 17.7 MB of CPU reads per token, under 0.4 ms. Fill includes 1 GiB KV and 3 GiB compute buffers per card; the PRO 5000 fill also includes the 2 GiB display reserve and the memory of other processes. The Bn plan does not count the slowdown from sharing the PRO 5000 with a render at 99% utilisation, which was not measured.

### Sensitivity to the CPU rate (plan B)

| CPU expert rate | Decode, low GPU rates and O = 12 ms | Decode, high GPU rates and O = 3 ms |
|---:|---:|---:|
| 35 GB/s | 13.4 | 16.4 |
| 50 GB/s | 17.0 | 22.1 |
| 70 GB/s | 20.6 | 28.6 |
| 86 GB/s | 22.9 | 33.2 |
| 112 GB/s | 25.8 | 39.6 |

Values in tok/s, estimates [L6]. 112 GB/s is 0.75 × the measured 149.6 GB/s host read, as in the fit analysis's tier table [L2].

- The CPU term takes 36.2 of 58.9 ms (62%) in the low set and 21.1 of 30.1 ms (70%) in the high set of plan B, and 67-75% in plan B' [L6]
- The 22.2 tok/s central figure needs 50 GB/s with the high GPU rates and O = 3 ms, or 81 GB/s with the low GPU rates and O = 12 ms [L6]
- The low set applied to midagedev's own layout (6 GPU expert layers, 34 CPU layers, 8.7 ms GPU time) predicts 11.2 tok/s against the 20.41-20.73 tok/s he measured [L6][W3]. The low set therefore underestimates a host like his by 45%. This host has only the 50 GB/s mainline measurement, so the low set cannot be removed
- If this host reaches midagedev's back-solved CPU rate of 85-94 GB/s, plan B lands in the 86 GB/s row or above: 22.9-33.2 tok/s or more (estimate) [L6]
- Both sets hold experts as resident pages. If other projects evict CPU-expert pages, misses go to the Hyper-V virtual disk at 3.3-4.2 GB/s or less, which the arithmetic does not cover [L1]

## Corrections to entry 4

1. **Checkpoint source** - the vcruz305 Q3_K_M is the reference file of ik_llama.cpp's V4.1 port, not a file built for another fork that might fail to load. midagedev did not publish a separate Q3_K_M recipe [W3]
2. **Expert size per layer** - 5.999 GiB for layers 2-39 and 6.526 GiB for layers 0-1 (down projection Q5_K), not 6.01 GiB for all 40 layers [L4]
3. **Dense bytes per token** - 3.731 GB, not about 4.2 GB. The change adds 0.3 tok/s to the central figure [L4][L6]
4. **Defect #2519 scope** - the defect is not limited to MXFP4 experts on CUDA. The 2026-10-15 analysis places the cause in a missing graph dependency that the backend split of this exact placement exposes, at n_kv 42k-155k. The fix is unmerged on 2026-10-16 [W1][W14]
5. **sm_120 evidence** - no successful V4.1 run of ik_llama.cpp on sm_120 has been published with any GPU placement, and none under WSL2 [W1][W15]
6. **Context** - "practical about 200K (#2683)" overstates what is demonstrated. midagedev's coherent GPU-split V4.1 runs used `-c 16384` and 200-token completions [W3]. The NaN race of #2519 starts at about 42K tokens [W1]; VanceVagell reports no NaN over more than 1M tokens with his unmerged fix applied, on a GPU model he does not name [W1]. Issue #2683 adds silent context loss above about 200K [W2]. The 0.6-1.2M-token KV capacity has no source: no V4.1 KV size per token is published for ik_llama.cpp, and the packed KV cache types of PR #2499 were closed without merge [W11]
7. **Card availability** - the 13+9 plan needs both cards free of other projects. During this workflow another project held 25.7 GiB of the PRO 6000 at 18:53 [L1], and another project held 5,920 MiB of the PRO 5000 at 99% utilisation at 20:04 [L7]. The plan that fits each observed state gives 19.9 and 21.8 tok/s central (estimates) [L6]
8. **Display card** - the plan keeps 54-60 GiB of model state resident on the PRO 5000 for as long as the server runs. The approval of 2026-10-16 asks to keep CUDA work on that card short. The fit analysis listed this as open question 5, and it remains open [L2]
9. **CPU rate** - the 50-86 GB/s band is not an ik_llama.cpp measurement on this host. 50 GB/s comes from mainline llama.cpp with gpt-oss-120b MXFP4 (E24-H83), 86 GB/s from another host. On that host the rate is at least 85 GB/s [L6][L8]
10. **Engram page cache** - a warm-up does not load the 78.8 GiB tables. Residency needs an explicit read of shards 2 and 5. midagedev's data show that decode loses only 2-4% when the rows are cold, so this item does not move the estimate [W3][L4]
11. **Disk** - the statement holds with the free space measured at 20:04 (1,339,147,427,840 B, which moves with other projects' writes): the three files together need 1,365.6 GB, and a stepwise conversion peaks at about 1,018 GB. A download of the 347.27 GB file avoids conversion [L7][W16]
12. **Startup** - 1-2 min covers moving the 136.5 GiB GPU part to the cards. Because the CPU-side weights stay memory-mapped, the 108-133 GiB of CPU experts and the Engram rows are read from disk on first use unless they are already in the page cache. Reading them takes about 28-43 s more at the measured sequential disk rate (estimate). `--prefetch-experts` (merged in PR #2101) can stream them before the first request [L1][W15]

## Remaining blockers

| Blocker | Kind | What clears it |
|---|---|---|
| #2519 read-before-write race in backend-split graphs | correctness, applies to this placement | the dependency-edge fix merged, or applied locally and tested past 42K tokens |
| No V4.1 run on sm_120 with experts or attention on CUDA that produced correct output | correctness | perplexity of the vcruz305 Q3_K_M with the 13+9 split on this host against a CPU-only run of the same file (open question 3 of the fit analysis) |
| CPU expert rate of ik_llama.cpp on this host unmeasured | speed | one `llama-bench` decode with `-ot exps=CPU` on the Q3_K_M at 32 threads, with the host load recorded |
| Both cards shared with other projects | capacity | free PRO 6000 and PRO 5000, or the B' and Bn layouts |
| Resident server on the display card | approval | a decision of the Star Colonel |
| #2683 context loss above about 200K, #2507 index-key deviation | quality | upstream fixes |
| No KL divergence for the Q3_K_M against the official checkpoint | quality | a KLD run with `llama-perplexity` against an official-precision reference |
| 187-211 GiB of a 347 GB checkpoint in host RAM | approval | approval under the project storage rule |

## Sources

Web sources, all read on 2026-10-16. GitHub API reads used `curl -sL --max-time 60 https://api.github.com/repos/ikawrakow/ik_llama.cpp/issues/<n>` and `.../issues/<n>/comments`, saved under `logs/deepseek-v41-verify-rank4/`.

- W1. ik_llama.cpp issue #2519 and its comments (NordicGoose 2026-09-23/24, ikawrakow 2026-09-24, VanceVagell 2026-10-15) - https://github.com/ikawrakow/ik_llama.cpp/issues/2519
- W2. ik_llama.cpp issue #2683 - https://github.com/ikawrakow/ik_llama.cpp/issues/2683
- W3. ik_llama.cpp PR #2455 and its comments (midagedev's measurements, file statement, pinned-weight note) - https://github.com/ikawrakow/ik_llama.cpp/pull/2455
- W4. ik_llama.cpp PR #2444, `GGML_CUDA_NO_PINNED_WEIGHTS` - https://github.com/ikawrakow/ik_llama.cpp/pull/2444
- W5. ik_llama.cpp PR #2506, V4.1 converter - https://github.com/ikawrakow/ik_llama.cpp/pull/2506
- W6. ik_llama.cpp PR #2507, index keys from the pre-RoPE latent - https://github.com/ikawrakow/ik_llama.cpp/pull/2507
- W7. ik_llama.cpp PR #2594, in-place RoPE crash (fixes issue #2578) - https://github.com/ikawrakow/ik_llama.cpp/pull/2594
- W8. ik_llama.cpp issue #2484, `compute_row_ids` invalid argument on sm_120 - https://github.com/ikawrakow/ik_llama.cpp/issues/2484
- W9. ik_llama.cpp issue #2525, IQ1_S experts on sm_120 - https://github.com/ikawrakow/ik_llama.cpp/issues/2525
- W10. ik_llama.cpp issue #1909 and its comments, WSL2 driver 610.x - https://github.com/ikawrakow/ik_llama.cpp/issues/1909
- W11. ik_llama.cpp PR #2499, packed KV-cache types (WebFetch) - https://github.com/ikawrakow/ik_llama.cpp/pull/2499
- W12. ik_llama.cpp PR #2584, shared compressed attention masks (WebFetch) - https://github.com/ikawrakow/ik_llama.cpp/pull/2584
- W13. ik_llama.cpp PR #2513, KLD variance clamp - https://github.com/ikawrakow/ik_llama.cpp/pull/2513
- W14. ik_llama.cpp `main`, `src/graphs/build_deepseek4.cpp` - `curl -sL https://raw.githubusercontent.com/ikawrakow/ik_llama.cpp/main/src/graphs/build_deepseek4.cpp`, then `grep -c lid_write` (0) and `grep -n ggml_rope_ext_inplace` (13 lines)
- W15. GitHub issue search over `ikawrakow/ik_llama.cpp` for `sm_120`, `sm120`, `Blackwell`, `5090`, `RTX PRO 6000`, `WSL`, `deepseek41`, `V4.1`, and for PRs created on or after 2026-10-14 - `https://api.github.com/search/issues?q=repo:ikawrakow/ik_llama.cpp+<term>`
- W16. Hugging Face model API for `vcruz305/DeepSeek-V4.1-Flash-GGUF` - https://huggingface.co/api/models/vcruz305/DeepSeek-V4.1-Flash-GGUF?blobs=true
- W17. vcruz305 model card - https://huggingface.co/vcruz305/DeepSeek-V4.1-Flash-GGUF/resolve/main/README.md
- W18. vcruz305 Q3_K_M shard 1 metadata keys - https://huggingface.co/vcruz305/DeepSeek-V4.1-Flash-GGUF/resolve/main/DeepSeek-V4.1-Flash-Q3_K_M-00001-of-00009.gguf (header bytes only, read on 2026-10-16 by the rank-1 verification agent of this workflow with `python3 -I logs/deepseek-v41-hfapi-scripts/gguf_keys_names.py`; output in `logs/deepseek-v41-verify-rank1/keys-vcruz305-q3km.txt`)
- W19. llama.cpp PR #28696 (WebFetch, first 100,000 of 125,091 characters) - https://github.com/ggml-org/llama.cpp/pull/28696

Local sources (paths relative to `/home/lab/workspace/learning/projects/gpu-benchmark`):

- L1. `reports/research/deepseek-v41/01-rig-survey.md` - VRAM occupancy at 18:53, PCIe copy rates, host RAM read, disk read, pinned-memory evidence, load average
- L2. `reports/research/deepseek-v41/03-fit-analysis.md` - entry 4, the tier table and the open questions; `logs/deepseek-v41-fit-estimate.log` - the entry's arithmetic
- L3. `reports/research/deepseek-v41/02-hybrid-engines.md`, `02-specialised-engines.md`, `02-checkpoints-quality.md` - step-02 findings on ik_llama.cpp and the GGUF files
- L4. `logs/deepseek-v41-verify-rank4/vcruz305-q3km-layer-bytes.log` - `python3 -I logs/deepseek-v41-verify-rank4/gguf_layer_bytes.py vcruz305/DeepSeek-V4.1-Flash-GGUF 'DeepSeek-V4.1-Flash-Q3_K_M-{i:05d}-of-00009.gguf' 9`
- L5. `logs/deepseek-v41-verify-rank4/vcruz305-q3km-engram-tensors.log` - per-tensor sums of the same headers (inline `python3 -I -` script, its output in the log)
- L6. `logs/deepseek-v41-verify-rank4/rank4-decode-redo.log` - the decode and fill arithmetic of this report (two inline `python3 -I -` runs, the second appended)
- L7. `logs/deepseek-v41-verify-rank4/rank4-host-state.log` - host state at 20:04:46: `cat /proc/loadavg`, `ps -eo pid,pcpu,etime,args --sort=-pcpu`, `readlink /proc/<pid>/cwd`, `grep -E 'MemTotal|MemAvailable|^Cached' /proc/meminfo`, `df -B1 /home/lab/.cache`, `nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv`, `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv`
- L8. `docs/experiments/quantized-inference-experiments.md` - E18-H58 (ik_llama.cpp on sm_120 under WSL2, `sed -n 1088,1092p`), E24-H83 (CPU expert calibration, `sed -n 1483,1490p`)
- L9. `docs/recipes/r13-qwen38-flash-next-strata.md` lines 3, 5, 60 - Strata (llama.cpp/ggml) measured on this host on 2026-10-16; the driver on that date is KMD 616.92 per the `nvidia-smi` header in L1
- L10. `logs/deepseek-v41-verify-rank4/` - raw API responses (`issue-*.json`, `pr-2455*.json`, `search-*.json`, `hf-vcruz305.json`, `hf-vcruz305-README.md`, `ik-main-build_deepseek4.cpp`)

<!-- complete -->
