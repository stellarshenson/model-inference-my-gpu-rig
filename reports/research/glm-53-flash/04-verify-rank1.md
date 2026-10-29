# GLM-5.3-Flash - check of shortlist entry 1 (Project Maya + Maya-L)

Research step 04 of the GLM-5.3-Flash workflow, dated 2026-10-16. It checks shortlist entry 1 of `03-fit-analysis.md`: Project Maya v1.1.x serving the `peasantsmith` Maya-L GGUF as a layer split over the RTX PRO 6000 Max-Q (nvidia-smi index 1) and the RTX PRO 5000 72GB (index 2), with the MTP draft pipelined across the two cards. No inference engine was installed or started and no weights were downloaded. New local work: a read of the Maya source at commit `e05fe731` (2026-10-16 22:09 +0100, version 1.1.14), three short CUDA probes on the PRO 6000 and the PRO 5000 (host pointers, pinned memory at the placement's size, the layer-split hop, device read rate), and a redo of the decode and pinned-memory arithmetic.

Number labels: **measured** (by whom, on which hardware), **claimed** (stated by a source without a published method), **estimate** (derived here; the arithmetic is in `logs/glm-53-flash-verify-rank1/verify-arith.log`). Web sources were read on 2026-10-16. Paths are relative to `/home/lab/workspace/learning/projects/gpu-benchmark`; Maya source paths are relative to the clone `logs/glm-53-flash-verify-rank1/src/project-maya` (`git clone --depth 1 --filter=blob:limit=2m https://github.com/mw00/project-maya.git`).

## Verdict

**Weakened.** No finding stops the placement, and the decode band of 03 is reproduced exactly, but four of the six listed claims could not be confirmed and four statements of the entry need correction.

- **Confirmed** - device order and the automatic split (source); Maya-L's size and formats (Hugging Face API, file headers); the repository's age and license; the hop cost (measured here, with a caveat); the mechanisms Maya's RAM tier needs under WSL2 at the size the pair needs (measured here): `cudaHostAlloc` host pointers are device pointers on both cards, and 20 GiB + 3 GiB pinned in one process succeeded
- **Not confirmed** - any Maya run under WSL2; the MTP factor of 0.532 for Maya's pipelined two-card draft (Maya's own cost model gives a higher figure, Maya's maintainer states that fully resident decode is limited by the per-layer kernel chain); an independent KL check of Maya-L; a `/v1/messages` run with the r12 launcher (the source maps `max` correctly)
- **Corrected** - the local CUDA 13.2.86 toolkit lacks two headers Maya's engine includes, so the build fails until a header workaround is applied; the RAM tier does not pin "all free RAM except about 6 GB" in this placement, it is capped at what the VRAM pool does not hold plus spares and the prompt path's lendable share, about 16.5 GiB; total pinned host memory is about 21.6 GiB, not 2.3 + 2.8 GiB; the hop carries 64 KiB, not 32 KiB; the 90% fill and the display reserve need explicit Maya flags
- **Speed** - 49.4 / 74.4 / 59.4 tok/s (low / high / central) recomputed exactly with 03's method; 43.1 central with the rig survey's tiers (03 printed 43.8 because its row left out the RAM-tier misses); 69-106 tok/s under Maya's own pipelined cost model (estimate, not measured anywhere for this pair)
- **Single-card variant** (PRO 6000 alone, 37.1 tok/s) needs about 71.1 GiB pinned through `cudaHostAlloc`, above every amount proven on this host (23 GiB with this API today, 46.84 GiB with `cudaHostRegister` in r13, 63.3 GiB by FreeToken in r11)

## Claims checked

| # | Claim of the entry | Finding | Status | Source |
|---|---|---|---|---|
| 1a | Maya's CUDA engine builds for arch 120 | `CMakeLists.txt` lines 66-72 default to `CMAKE_CUDA_ARCHITECTURES 120` ("developed and measured on sm_120"); `maya.py` `arch_setting` passes the chosen cards' arch (lines 1135-1141); measured build `{"archs": [120]}` on an RTX PRO 6000 WS under Linux 7.0 in Docker (@yundddd, #172). On this host the build needs two headers that `/usr/local/cuda` 13.2.86 lacks (row C1) | Confirmed elsewhere; blocked here until C1 is applied | [W2]; [W6]; L1, L2 |
| 1b | Serves under WSL2 after its warning | Setup only warns: `maya.py` lines 865-867 ("this is WSL2, which Maya does not support: WSL2's driver pins only about 1 GB ..."), then continues; only the HIP path refuses WSL (lines 637-638). An issue search for "wsl" returns 3 issues, none a WSL2 run (#65 and #67 are native Windows; #86 repeats the 1 GB statement). Maya's GLM-specific RAM-tier code (`glm_fast_path.cu`) was never run on this host; r13's Strata never read its arena from the GPU (all experts in VRAM) | Not confirmed | [W1]; [W8]; L2; `docs/recipes/r13-qwen38-flash-next-strata.md` |
| 1c | Pinning under WSL2 has no 90 GB per-process cap like native Windows (#147) | Not probed (the workflow forbids a limit probe). The pair placement needs about 21.6 GiB pinned (row C3); one process pinned 20 GiB `cudaHostAlloc(Portable)` + 3 GiB `cudaHostAlloc(Mapped\|Portable)` today without error, and both cards read the 20 GiB block through its host pointer with a correct sum (measurement M2). #147: on native Windows both `cudaHostAlloc` and `cudaHostRegister` stop near 90 GB, owner: "The cap is the driver's". The cap question decides only the single-card variant (71.1 GiB) | Not confirmed; not needed for the pair | [W5]; M2 |
| 2 | `STRATA_GLM_SPLIT=auto` with `--gpus` follows `CUDA_DEVICE_ORDER=PCI_BUS_ID` and puts at least 98% of the experts on the pair | `serve/server.py` lines 1222-1231 set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES` to the config's GPUs, "numbered as nvidia-smi does" (issue #51); lines 1213-1219 add `--layer-split auto` for more than one GPU. With `--gpus 1,2`, CUDA0 is the PRO 6000 (bus 0xE1) and CUDA1 the PRO 5000 (0xE2), as the probe printed. Maya's pool takes free VRAM less 700 MiB (`docs/SETTINGS.md` lines 174-177), which holds every expert of Maya-L on the pair (03: 100%); at 03's 90% fill 98.3%. The split search prices time: at the read rates measured today (M4) a balanced split gives the PRO 6000 a 0.572 share, 83.3 GiB, inside 03's 83.8 GiB | Confirmed in source and arithmetic; not run | L2; M1; M4; [W3] |
| 3 | MTP drafting pipelined over two cards reaches at least 0.532 of the published bandwidth | Maya's two-card MTP is a one-token draft: "the head group runs the draft's position while the rest finish the current token, as the two halves of a two-GPU split do" (`docs/SETTINGS.md` line 74); "the pipelined decode: a token costs the slower part" (engine log in #149); "a rejected one costs the first GPU a redo" (line 70). The 0.532 factor comes from Strata's single-card four-token draft (r13) and does not measure this mechanism. Maya's single-draft acceptance: 62-81% (2x CMP 170HX, #22), 82-83% (2x V100, CHANGELOG v1.0.24), about 76% (AMD pair, `docs/AMD_MAYA.md`), all claimed by those reporters. Under Maya's cost model the factor on 03's summed time is 0.53-0.78 (estimate, section below). Against it: the maintainer wrote in #22 that "When every expert is in VRAM ... decode is bound by the small-kernel chain per layer, not by memory"; no fully resident Blackwell pair has been measured | Not confirmed | [W3]; [W4]; [W7]; L2; L5 |
| 4 | The layer-split hand-off without P2P costs at most 0.15 ms per token | The hop is a 64 KiB fp32 copy (hc 4 × n_embd 4,096 × 4 B; `glm_fast_path.cu` line 911; `glm_rows.cu` lines 573-580: D2H on the first card, event, H2D on the second; #149 log: "one 64 KB host hop per boundary per token"). Measured here: a queued A→B→A round (64 KiB one way, 64 B back, cross-device events) 68-156 µs per round, median 88 µs over 9 repetitions; 8 of 9 under 0.15 ms (M3) | Confirmed, one repetition at 0.156 ms | M3; L2 |
| 5 | Maya-L KL 0.188 and 99.2% zero-shot accuracy hold in an independent KLD run against an official-precision reference | Only the maintainer's numbers exist: 8 held-out texts (7,672 tokens) through Maya's engine against the FP8 model run layer by layer in PyTorch; 400 questions per task on 5 tasks (`bench/results/MAYA-L.md`). The quant-fidelity registry (revision `394b6475`, last modified 2026-09-10) has no Maya entry; Maya-L was uploaded 2026-10-07. A web search found only Maya's own release notes | Not confirmed | [W9]; [W10]; [W11]; [W12] |
| 6 | `/v1/messages` works with the r12 Claude Code launcher at effort `max` | README: Anthropic's API at `/v1/messages`, `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` (line 134). `serve/frontend.py` lines 383-391 read `output_config.effort` and lines 86-90 map `max` and `xhigh` to GLM's `max`; `thinking: {"type": "disabled"}` turns thinking off; `adaptive` falls through to the effort. Thinking blocks carry an empty `signature` (`serve/server.py` line 2545), which Claude Code accepted from Strata in r13. Maya's own default level is High (README line 139), so the launcher must send `max`. No request was sent | Confirmed in source; not run | [W1]; L2; `docs/recipes/r12-claude-code-local-model.md` lines 40-45 |

Blockers named by the entry:

| Blocker | Finding | Source |
|---|---|---|
| No Maya run under WSL2; setup prints "Not WSL2" and continues | Correct: no report in the issue tracker; the setup warning is a warning | [W8]; L2 |
| The default RAM tier pins all free RAM except about 6 GB (about 430 GiB here) unless `STRATA_GLM_RAM_GB` caps it | Wrong for this placement. The budget is MemAvailable less 6 GB, but each class is capped at "the experts of the class that the VRAM pool does not hold, plus the free slots" (`glm_fast_path.cu` lines 1478-1487). #149 shows it: 393 GB of RAM, 298 GB available, tiers 36.36 + 42.52 GB pinned. The pair needs about 16.5 GiB of tier; `STRATA_GLM_RAM_GB` is optional | L2; [W3] |
| The layout needs the PRO 6000 free of the other project's 25.7 GiB | Correct. At 23:25-23:29 the PRO 6000 showed 0 MiB used (`nvidia-smi`, probe logs); at 18:53 it held 26,336 MiB (rig survey) | M1; rig survey |
| PRO 5000 confirmation needed; about 61 GiB resident on the display card | Correct (59.4 GiB of weights + 2.2 GiB reserve) | 03 |
| Repository 10 days old | Correct: `created_at` 2026-10-06T22:55:13Z, MIT, 946 stars, 118 forks, 46 open issues; version 1.1.14 on 2026-10-16 | [W13] |

Checkpoint facts, re-read: 4 files under `Maya-L/`, 156,319,213,408 bytes (145.58 GiB), repository created 2026-10-07, last modified 2026-10-09, MIT, not gated [W10]. Header: routed experts IQ3_S 81.21 GiB (84 tensors), IQ4_XS 40.64 GiB (34), Q5_K 12.38 GiB (8); MTP block 4.22 GiB (experts Q4_K / Q5_K); attention, shared experts and dense layers Q6_K, KDA gates and indexer Q8_0 (`logs/glm-53-flash-hfapi/headers/gguf__peasantsmith_GLM-5.3-Flash-Maya-GGUF__Maya-L.txt`). Matches the entry.

## Measurements on this workstation

All three probes are CUDA C programs compiled with `/usr/local/cuda/bin/nvcc -O2 -arch=sm_120` (13.2.86) and run with `export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2; timeout 110 ./<probe>`. Sources and logs are in `logs/glm-53-flash-verify-rank1/probe/`. At the start of each run the PRO 6000 had 0 MiB in use and 0% utilization, the PRO 5000 856 MiB (display) and 0-12%; the PRO 4000 was not touched.

### M1 and M2 - host pointers and pinned memory under WSL2

Maya's RAM tier is allocated with `cudaHostAlloc(..., cudaHostAllocPortable)` per class (`glm_fast_path.cu` line 1548; #147: "The tier allocation goes through cudaHostAlloc(cudaHostAllocPortable) per class"), and the device tables store the host address (`glm_fast_path.cu` lines 3383, 4528), which GPU kernels read directly (#147, owner). The DeepSeek check of rank 2 found that for `cudaHostRegister`'d memory on these cards the host address is not a device address (attribute 91 = 0). The probe tested the API Maya uses.

| Check | PRO 6000 (bus 0xE1) | PRO 5000 (bus 0xE2) | Log |
|---|---|---|---|
| `unifiedAddressing` / `canMapHostMemory` / `canUseHostPointerForRegisteredMem` / `pageableMemoryAccess` | 1 / 1 / 0 / 0 | 1 / 1 / 0 / 0 | `wsl-probe.log` |
| `cudaHostAlloc` 64 MiB with Portable, Default, Mapped\|Portable: `cudaHostGetDevicePointer` = host pointer | yes, all three | yes, all three | `wsl-probe.log` |
| Kernel sum through the host pointer of each 64 MiB block | correct, no error | correct, no error | `wsl-probe.log` |
| One process: `cudaHostAlloc(Portable)` 20 GiB, then `cudaHostAlloc(Mapped\|Portable)` 3 GiB | both succeeded: 16.60 s and 4.35 s; 3 GiB block host pointer = device pointer | - | `pin-need.log` |
| Kernel sum over the last 64 MiB of the 20 GiB block through its host pointer | correct, no error | correct, no error | `pin-need.log` |

Measured by this check, 2026-10-16 23:25-23:26. Commands: `./wsl_probe` (three runs), `./pin_need` (one run). This is a fixed-size allocation at the placement's need, not a search for the limit. It contradicts Maya's "WSL2's driver pins only about 1 GB" (`maya.py` line 866; #86) for `cudaHostAlloc` at 23 GiB. Pinning ran at about 1.2 GiB/s, so a 21.6 GiB start adds about 18 s (estimate).

### M3 - layer-split hop

Pattern of `glm_rows.cu` lines 573-580: 64 KiB `cudaMemcpyAsync` D2H on card A's stream into `cudaHostAlloc` memory, `cudaEventRecord`, `cudaStreamWaitEvent` on card B, 64 KiB H2D on card B. 2,000 iterations per repetition, 3 repetitions per run, 3 runs (23:25:05, 23:25:19, 23:25:21).

| Run, repetition | One-way hop, host waits each time, median (µs) | p10-p90 (µs) | One kernel launch + sync on A, median (µs) | Queued A→B→A round with a tiny kernel on each card (µs) |
|---|---:|---|---:|---:|
| 1, 0 | 80.6 | 50.9-102.0 | 21.1 | 87.3 |
| 1, 1 | 90.7 | 75.9-103.5 | 21.4 | 102.7 |
| 1, 2 | 99.5 | 79.9-114.5 | 24.4 | 155.7 |
| 2, 0 | 67.5 | 55.3-82.9 | 26.5 | 96.9 |
| 2, 1 | 89.0 | 75.3-102.2 | 21.4 | 82.2 |
| 2, 2 | 60.7 | 51.1-74.6 | 25.5 | 68.1 |
| 3, 0 | 93.4 | 79.2-107.1 | 25.5 | 87.8 |
| 3, 1 | 52.0 | 45.9-64.0 | 21.4 | 85.5 |
| 3, 2 | 88.6 | 75.3-104.6 | 26.4 | 130.2 |

Measured by this check (`wsl-probe.log`). The queued round is the cost one pipelined token step pays for both directions; median 87.8 µs, range 68.1-155.7 µs.

### M4 - device read rate

Grid-stride 16-byte streaming loads over a 4 GiB buffer, 20 timed passes per configuration, two block counts, two runs (`./read_bw`, 23:28:33, `read-bw.log`).

| Card | Median read (GB/s) | Range of medians | Published | Fraction |
|---|---:|---|---:|---:|
| PRO 6000 Max-Q (188 SMs) | 1,641 | 1,639.4-1,642.0 | 1,792 | 0.916 |
| PRO 5000 72GB (110 SMs) | 1,228 | 1,224.6-1,230.5 | 1,344 | 0.914 |

Measured by this check. Both cards reach the same fraction of the published figure, so 03's split of per-token bytes by published bandwidth is supported. This is a raw read rate, not a decode efficiency. The rig survey's D2D copy figure for the PRO 6000 (1,092.6 GB/s, 61%) was taken while an unidentified load ran on that card and is not used here.

## Decode arithmetic, redone

Per-token bytes from 03 (header bytes): 4.003 GB routed + 7.128 GB non-expert = 11.131 GB. All rows are estimates (`python3 -I logs/glm-53-flash-verify-rank1/verify_arith.py | tee logs/glm-53-flash-verify-rank1/verify-arith.log`).

| Method | Low (tok/s) | High (tok/s) | Central (tok/s) | Terms |
|---|---:|---:|---:|---|
| 03's method, recomputed | 49.4 | 74.4 | 59.4 | split 0.585 / 0.415 at published bandwidth; e 0.365 / 0.532; hop 0.15 ms; 1.7% RAM-tier misses at 82.8 GB/s in the low set. Matches 03 |
| Same, hop replaced by the measured round | 49.4 | 74.9 | 59.5 | 0.156 ms (low), 0.068 ms (high) |
| Rig survey tiers, as the DeepSeek study used them | 31.0 | 70.6 | 43.1 | PRO 6000 654 / 1,150 GB/s, PRO 5000 490.5 / 863 GB/s, non-bandwidth time 12 / 3 ms, misses included. 03 printed 43.8 because its row has no miss term |
| Same, without the non-bandwidth time | 49.4 | 89.6 | 63.7 | the 1,150 GB/s high tier is a dense-model figure (E22-H73) |
| Maya's pipelined model | 69.1 | 106.0 | 86.3 (mid case) | balanced split; per token = card time × (2 − acceptance) + hop round; draft block on the last card 0.27-0.74 GB (MTP layer 0.15 GB + 8 MTP experts 0.12 GB + draft head over at most 90% of the vocabulary, `glm_mtp.cu` lines 205-230); low e 0.365, acceptance 0.62, hop 0.156 ms; mid e 0.40, 0.76, 0.088 ms; high e 0.454 (Maya-M, #172), 0.83, 0.068 ms |
| Maya, token by token (`STRATA_GLM_NO_SPEC=1`) | 51.0 | 63.7 | - | same terms, no draft |

- The factor that Maya's model implies on 03's summed time is e × 2 / (2 − acceptance): 0.53 at e 0.365 and 62% acceptance, up to 0.78 at e 0.454 and 83%. 03's high factor 0.532 sits at the bottom of that range
- Two observations point the other way and are not in any row: the maintainer's statement that fully resident decode is limited by the per-layer kernel chain (#22), and this host's 21-26 µs per launch-and-sync (M3) under WSL2, where Maya's per-layer chain has never been timed. The only fully resident pair measured with Maya's MTP pipeline is 2x CMP 170HX (GA100, v1.0.6) at 15.4-17.5 ms per token with Maya-M (#22); the bandwidth of that 64 GB card variant is not published, so no factor is derived from it
- On one RTX PRO 6000 WS (500 W, native Linux) Maya-M ran 12.15-12.55 ms per token with 98% VRAM hits and no drafting (#172): e 0.454 on 10.038 GB per token. The reporter found no gain at 600 W; the 300 W Max-Q here was not measured
- Conclusion: the entry's band 49.4-74.4 is not contradicted by any measurement; it rests on a factor taken from a different drafting mechanism, and the one model of Maya's own mechanism gives higher figures. The estimate stays an estimate

## Corrections to the entry

| ID | Entry statement | Correction | Source |
|---|---|---|---|
| C1 | Effort "low to medium: one setup script, as Strata in r13" | Maya's `src/core/glm_fast_path.cu` includes `cuda_profiler_api.h` (line 29) and `nvtx3/nvToolsExt.h` (line 32); `/usr/local/cuda` (13.2.86) on this host has neither. The README's workaround: `python3 -m pip install --target .cuda-headers nvidia-cuda-profiler-api==<13.2.x> nvidia-nvtx==<13.2.x>`, then `CPATH="$PWD/.cuda-headers/nvidia/cu13/include" ./maya.sh --setup` (checked by Maya only with CUDA 13.3 wheels). Strata (r13) needed neither header | `find /usr/local/cuda-13.2/ /usr/local/cuda/ -name cuda_profiler_api.h -o -name nvToolsExt.h` (no output); `ls /usr/local/cuda/include \| grep -i -E "nvtx\|profiler"` → only `cudaProfilerTypedefs.h`; README lines 167-180 [W1] |
| C2 | "The default RAM tier pins all free RAM except about 6 GB (about 430 GiB here) unless `STRATA_GLM_RAM_GB` caps it" | The tier is capped per class at the experts the pool does not hold plus spares and the prompt path's lendable share; in this placement about 16.5 GiB. README line 126 ("pins most of the free RAM (all but about 6 GB)") describes the budget, which binds only when the model does not fit | `glm_fast_path.cu` lines 1385-1388, 1478-1487; #149 |
| C3 | "2.3 GiB sit in a pinned RAM tier. KV streaming pins 2.8 GiB at 262,144 tokens" | Pinned total about 21.6 GiB (23.2 GB): tier 16.5 GiB = experts not in VRAM 2.47 GB + lendable tail 12.67 GB (5.39 + 7.28 GB borrowed by the prompt path per part in #149) + spares 2.56 GB (5 slots per MoE class, 43 classes); KV streaming 3.15 GB (12 KB per token, `maya.py` line 93); disk landing rings 2.38 GB. Inside the 23 GiB pinned in M2 | `verify-arith.log`; #149; L2 |
| C4 | Hand-off "32 KiB per token per card boundary (4 mHC streams × 4,096 × 2 B)" | 64 KiB: the hop is fp32 (4 × 4,096 × 4 B). The 0.15 ms charge still holds within the measured 0.068-0.156 ms round | `glm_fast_path.cu` line 911; #149; M3 |
| C5 | "PRO 6000: 83.8 GiB of weights ... PRO 5000: 59.4 GiB ... plus a 2.9 GiB display reserve, both at 90% fill" | Maya's defaults leave 700 MiB free on every card (`--vram-reserve-mib`, `--vram-reserve-later-mib`); 03's layout needs both flags set (about 9.6 GiB on the PRO 6000 and 7.2 GiB on the PRO 5000, which is the later GPU). With the defaults the display card runs at 0.7 GiB free; the README notes that a full card under Windows pages GPU memory to system RAM and decodes "several times slower" | `docs/SETTINGS.md` lines 174-177; README troubleshooting [W1] |
| C6 | "MTP drafting pipelined over two cards ... GLM acceptance length measured elsewhere is 2.23-2.31; r13 gave about 2.04 tokens per step" | Those figures describe multi-token drafts verified in one pass. Maya's two-card MTP drafts one token and overlaps the two halves; its parameter is the per-draft acceptance, 62-83% (claimed by Maya users and maintainer) | `docs/SETTINGS.md` lines 35, 70, 74; #22; CHANGELOG line 651 |
| C7 | Comparison row "with the DeepSeek study's tier method the GLM figure is 43.8" | 43.1 when the 1.7% RAM-tier misses are counted as in the main estimate | `verify-arith.log` |
| C8 | Startup 145.6 GiB at 1.52 GiB/s = 96 s + about 25 s | Add about 18 s for pinning 21.6 GiB at the 1.2 GiB/s measured in M2 (estimate) | M2 |

## Risks the entry does not name

- **Pinned-memory correctness under WSL2** - FreeToken issue #291 reports that, after heavy pinned-allocation churn under WSL2 (driver 591.86, CUDA 13.0), host-to-device copies from pinned memory return success but leave zeros; Maya's tier moves experts between pool and RAM tier continuously (`cudaMemcpyAsync` at `glm_fast_path.cu` line 4677). Untested on driver 616.92 (DeepSeek check of rank 3)
- **Setup warnings that do not apply** - besides the WSL2 warning, the setup warns that the model folder "is on a spinning hard disk" when `lsblk` reports ROTA 1 (`maya.py` lines 474-483, 1588-1589); every Hyper-V virtual disk here reports ROTA 1 (rig survey). Both are warnings only
- **Release rate** - versions 1.0.x to 1.1.14 in 10 days; v1.1.13 changed the eviction rule and the answers on NVIDIA (CHANGELOG lines 7-54). A recipe should pin a commit
- **Single-card variant** - 61.7 GiB tier + 6.5 GiB lendable tail (#172) + 2.9 GiB KV = about 71.1 GiB pinned through `cudaHostAlloc`; if WSL2 refuses part of it, Maya measures the room left and serves the rest from the virtual disk at 3.3-4.2 GB/s (`glm_fast_path.cu` lines 1556-1575)
- **Held PRO 6000** - with 25.72 GiB held, the tier grows to 28.0 GiB of experts + tail + spares, about 47.3 GiB pinned with KV and rings (estimate), at the 46.84 GiB proven with `cudaHostRegister` and above the 23 GiB proven with `cudaHostAlloc`
- **Alternative drafter** - Maya's DFlash2 drafter measured +12% over the MTP block on an RTX 3090 + RTX 5060 Ti pair with Maya-L (claimed by Maya, `docs/SETTINGS.md` lines 279-297); its license is CC BY-NC-ND 4.0 (non-commercial)

## Checks that would settle the open claims

1. Build: header wheels for CUDA 13.2 in a project-local folder, then `./setup.sh --check` and `./maya.sh --setup --gpus 1,2 --model Maya-L --no-start` (after the Star Colonel confirms the PRO 5000)
2. One launch with `--vram-reserve-mib 9800 --vram-reserve-later-mib 7400`, then `./maya.sh --bench` twice: once as configured, once with `STRATA_GLM_NO_SPEC=1`, which separates the pipelined MTP gain from the per-card factor
3. `/v1/messages` with the r12 launcher at `CLAUDE_CODE_EFFORT_LEVEL=max` and the r12 test task
4. An independent KL figure for Maya-L on a published protocol against an official-precision reference

## Sources

Web sources, all read on 2026-10-16:

- W1. Project Maya README (raw, `main`) - https://raw.githubusercontent.com/mw00/project-maya/main/README.md (saved as `logs/glm-53-flash-verify-rank1/web/README.md`); also `maya.py`, `docs/SETTINGS.md`, `docs/SETUP.md`, `docs/WINDOWS.md` from the same path
- W2. Project Maya issue #172, RTX PRO 6000 WS speed report (@yundddd) - https://github.com/mw00/project-maya/issues/172 (`curl -sL`, `web/issue-172.txt`)
- W3. Project Maya issue #149, 2x RTX 5880 Ada speed report with engine log (@vjsyong) - https://github.com/mw00/project-maya/issues/149 (`web/issue-149.txt`)
- W4. Project Maya issue #22, 2x CMP 170HX fully in VRAM, and the maintainer's reply - https://api.github.com/repos/mw00/project-maya/issues/22 and `/comments` (`web/issue-22*.json`)
- W5. Project Maya issue #147, Windows page-locking cap - https://github.com/mw00/project-maya/issues/147 (`web/issue-147.txt`)
- W6. Project Maya `CMakeLists.txt`, `serve/server.py`, `serve/frontend.py`, `src/core/*.cu` at commit `e05fe731` - https://github.com/mw00/project-maya (shallow clone, L2)
- W7. Project Maya `CHANGELOG.md` (v1.0.24 acceptance, v1.1.13, v1.1.14) and `docs/AMD_MAYA.md` (two-GPU section) - same clone
- W8. GitHub issue search for "wsl" in the repository - https://api.github.com/search/issues?q=repo:mw00/project-maya+wsl (3 results: #65, #67, #86; `web/issues-wsl.json` and the bodies of the three issues)
- W9. Maya-L results - https://raw.githubusercontent.com/mw00/project-maya/main/bench/results/MAYA-L.md (`web/bench_results_MAYA-L.md`)
- W10. Maya GGUF file listing and metadata - `curl -s "https://huggingface.co/api/models/peasantsmith/GLM-5.3-Flash-Maya-GGUF/tree/main?recursive=true"` and `.../api/models/peasantsmith/GLM-5.3-Flash-Maya-GGUF` (`web/hf-maya-tree.json`)
- W11. Quant-fidelity registry file listing - `curl -s "https://huggingface.co/api/datasets/malaiwah/quant-fidelity-registry/tree/main?recursive=true"` (614 entries, none with "maya" or "peasant"; `web/registry-tree.json`)
- W12. Web search `"Maya-L" GLM-5.3-Flash KL divergence perplexity` - returned only Maya's own v1.0.18 release notes (https://newreleases.io/project/github/mw00/project-maya/release/v1.0.18)
- W13. Repository metadata - https://api.github.com/repos/mw00/project-maya (`web/repo.json`)
- W14. NVIDIA CUDA on WSL User Guide v13.4, Known Limitations: "Pinned system memory ... availability for applications is limited" (no figure given) - https://docs.nvidia.com/cuda/wsl-user-guide/index.html

Local sources:

- L1. `find /usr/local/cuda-13.2/ /usr/local/cuda/ -name cuda_profiler_api.h -o -name nvToolsExt.h`; `ls /usr/local/cuda/include | grep -i -E "nvtx|profiler"`; `nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv`
- L2. Maya source at `e05fe731`: `grep -n` and `sed -n` over `maya.py` (lines 93-95, 474-483, 637-638, 865-867, 1135-1199, 1588-1589), `setup.py` (596-597), `serve/server.py` (1203-1231, 2545), `serve/frontend.py` (86-110, 380-391), `CMakeLists.txt` (61-82), `src/core/glm_fast_path.cu` (29, 32, 262-320, 420-431, 890-912, 1385-1600, 3375-3384, 4520-4545), `src/core/glm_rows.cu` (565-585), `src/core/layer.cpp` (620-640), `src/core/glm_mtp.cu` (205-230), `src/core/glm_memory.hpp` (64-76)
- L3. Probes M1-M4: `logs/glm-53-flash-verify-rank1/probe/wsl_probe.cu`, `pin_need.cu`, `read_bw.cu`; logs `wsl-probe.log`, `pin-need.log`, `read-bw.log`
- L4. `logs/glm-53-flash-verify-rank1/verify_arith.py`, output `verify-arith.log`; `logs/glm-53-flash-fit/fit_estimate.py` lines 311-322 (DeepSeek-method row); `logs/glm-53-flash-fit/fit-estimate.log` lines 32-41, 93
- L5. `reports/research/glm-53-flash/03-fit-analysis.md`; `reports/research/deepseek-v41/01-rig-survey.md`; `reports/research/deepseek-v41/04-verify-rank2.md` (attribute 91, zero-copy rates) and `04-verify-rank3.md` (FreeToken #291); `docs/recipes/r12-claude-code-local-model.md`; `docs/recipes/r13-qwen38-flash-next-strata.md`
- L6. `logs/glm-53-flash-hfapi/headers/gguf__peasantsmith_GLM-5.3-Flash-Maya-GGUF__Maya-L.txt` - Maya-L tensor groups
<!-- complete -->
