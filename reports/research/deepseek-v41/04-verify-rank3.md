# DeepSeek V4.1 Flash - check of shortlist entry 3 (FreeToken `main` + official checkpoint)

Research step 04, dated 2026-10-16. This is an adversarial check of shortlist entry 3 in `03-fit-analysis.md`: FreeToken `main` (PR #603, merged 2026-10-07) serving the official `deepseek-ai/DeepSeek-V4.1-Flash` checkpoint on the RTX PRO 6000 Max-Q alone. The check re-read every cited web source on 2026-10-16. It read the FreeToken source at `main` commit `9b68e00` (2026-10-16 06:23 UTC): single files were fetched as text with `curl` into the session scratchpad. Nothing was built, installed or started. The arithmetic is in `logs/deepseek-v41-verify-rank3.log`.

Number labels: **measured** (by whom, on which hardware), **claimed** (stated by a source without a published method), **estimate** (derived here; the arithmetic is in the log). Web sources are V1-V17 and local sources are L1-L10; both lists are at the end.

## Verdict

**Weakened.** The engine supports this checkpoint and this GPU class. Under WSL2, however, FreeToken refuses the placement as written. It also does not use the Engram page cache that the placement counts on. The corrected central decode estimate is 18.9 tok/s, against 22.8.

- FreeToken compiles native code for sm_120 [V7 `setup.py` line 94]. It names the official checkpoint as known-good [V4]. Its maintainer measured 40.52 / 40.68 tok/s on an sm_120 RTX PRO 6000 Server Edition [V1]. The engine has already run on this Max-Q card under WSL2, with Qwen3.8 [L4]
- Under WSL2 the engine sets its pin budget to 40% of RAM: 201.28 GiB on this host. It does not measure the real limit. Because the 268.95 GiB of expert banks exceed that budget, a launch without `--moe-cpu-layers` stops with an error before it loads any bank [V7 `engine.py` lines 1465-1504; L9]. The FreeToken maintainer states that WDDM limits pinned memory to about 50% of RAM. With 503 GiB that is less than the 269 GiB that "no CPU-decode layer" needs [V8]
- With `--moe-cpu-layers auto` the engine moves 11 MoE layers to CPU decode: the first 6 (layers 0-5) and the last 5 (layers 35-39). The other 29 layers stay on the GPU path, which pins 194.99 GiB (estimate from the source formula) [V7 `engine.py` lines 1506-1528; L8]. The proven pinned allocation on this host is 46.84 GiB. A failed pin stops the startup, and the engine does not fall back to CPU decode on its own [V7 `engine.py` line 741, `host_banks.py` line 143]
- Engram rows are read from disk with `O_DIRECT` for every decode token, and the row store has "no RAM cache". The 172 GiB Engram page cache in the placement does not exist in FreeToken. The read latency of the virtual disk, which this cost depends on, is unmeasured [V7 `engram_table.py` line 5, `row_store_ext.cpp` lines 1-4 and 130-162]
- The 40.5 tok/s measurement does not carry over to this host. That run used torch 2.11 / Triton 3.6, before `main` moved to torch 2.14.1 / Triton 3.8. It pinned all 40 layers under native Linux. To reach 40.5 tok/s with this host's measured DRAM rate, the cache hit share would have to be 0.53-0.61 (estimate) [V1; V12; L8]
- Three of the six claims are not confirmed (hit share, Engram cost, WSL2 startup), and one premise is wrong (Engram page cache). The AVX-512 claim is confirmed. The slot-count claim holds approximately, and only while the card is empty

With a central estimate of 18.9 tok/s, entry 3 falls below entry 4 (ik_llama.cpp Q3_K_M, 22.2) in the `03-fit-analysis.md` ordering.

## Corrected entry

| Item | Entry in `03-fit-analysis.md` | Corrected | Label | Source |
|---|---|---|---|---|
| Launch | not stated; "pinned as far as WSL2 allows" | `ft bench bw --model dsv4.1-flash --gpu <P6 uuid>`, then `ft serve ... --gpu <P6 uuid> --moe-strategy hybrid --moe-cpu-layers auto --moe-cache-auto --kv-reserve-tokens <N>`; untested | the flags exist in the CLI reference | V5; V7 `engine.py` 1412-1528 |
| MoE layers on the GPU path | 40 | 29 (layers 6-34); 11 on CPU decode (0-5, 35-39) | estimate from `_auto_cpu_layers`: n = ceil(40 × (1 − 201.28 / 268.95)) = 11 | V7; L8; L9 |
| Pinned host memory | up to 269 GiB | 194.99 GiB pinned (29 × 6.72 GiB) + 73.96 GiB `mlock`ed (11 layers) | estimate; `ulimit -l` is unlimited, so `mlock` is not capped | V7 `engine.py` 681-700; L9 |
| Expert slots, card empty | 4,188 (27.3% of 15,360) | about 4,188, now serving 11,136 experts of 29 layers = 37.6% | 4,188 measured by jason-fxz on the Server Edition; equality on the Max-Q is an estimate | V1; L4 |
| Expert slots, 26,336 MiB held by the other project | 2,719 | about 2,866 (25.7% of 11,136): the engine uses 0.9 × free VRAM, so a held GiB costs 0.9 GiB of slots | estimate | V5 `--memory-ratio`; L8 |
| Host RAM | about 275 GiB + up to 172 GiB Engram page cache | about 275 GiB (269 GiB banks + 5.6 GiB Engram scales) + process memory; no Engram page cache | 275 claimed by jason-fxz; page cache removed per source | V2; V7 `engram_table.py` lines 3-6 |
| Engram reads | "streamed from the shards" + page cache | 48 rows per token (2 tables × 24), `O_DIRECT`, at least 4 KiB each = 192 KiB per token; the decode graph waits for them at layers 1 and 14 | source; Engram layer ids from the checkpoint config | V7 `engram_table.py` 1-20; L10 |
| Decode, card empty | 22.8 central (15.0-46.9) | 18.9 central (13.1-33.9), hit share 0.376 / 0.70, hybrid high 122.4 GB/s | estimate | L8 |
| Decode, 26,336 MiB held | 20.6 | 18.2 (12.4-33.9) | estimate | L8 |
| Decode, pin ceiling = 63.3 GiB (9 GPU + 31 CPU layers) | "15.0 if no expert banks can be pinned" | 14.4 (10.4-23.5); 13.5 (9.7-22.1) at the 46.84 GiB proven by Strata | estimate | L8 |
| Decode, `--moe-strategy offload` (no CPU co-compute on GPU layers) | not stated | 14.6 (10.2-25.8) | estimate | L8 |
| Prefill (time to first token) | not stated | at least 10.8 s per prefill chunk: split residency disables prefill overlap, and the 11 locked layers are copied through pageable memory (209.4 GB at 56.7 GB/s + 79.4 GB at 11.2 GB/s) | estimate; the Server Edition run's 5,295 ms mean TTFT matches 288.8 GB / 56.7 GB/s = 5.1 s | V1; V7 `engine.py` 703-708; L1; L8 |
| Context 1,048,576 tokens | capacity | capacity claimed (KV under 1 GiB at 1M); prefilling 1M tokens is 128 chunks × at least 10.8 s ≈ 23 min, if every 8,192-token chunk streams every expert layer | claimed [V2]; estimate | V2; V5 `--max-prefill-length`; L8 |

## Claims checked

| # | Claim | Finding | Status | Source |
|---|---|---|---|---|
| 1 | FreeToken `main` starts V4.1 under WSL2 on the Max-Q with driver 616.92, torch 2.14.1, nvcc 13.2 | Requirements met: Linux x86_64, driver r580+, a CUDA 13 `nvcc` for JIT [V3]; `main` pins `torch>=2.14,<2.15` [V7 `pyproject.toml` 54-57]; native code for sm_120 [V7 `setup.py` 94]; the README claims "native support for NVIDIA RTX 30, RTX 40, and RTX 50 series GPUs" [V6]. The engine served Qwen3.8 on this card under WSL2 and saw 93.86 GiB free at start [L4]. No V4.1 run of `main` under WSL2 was found (GitHub issue searches V17; web search). As written, the launch is refused: without `--moe-cpu-layers`, `_check_pin_budget` raises its "expert banks need ... GiB of pinned host RAM but the pin budget is ... GiB" error, here with 269.0 and 201.3 GiB (estimate from the source formula). With `auto` the launch needs 194.99 GiB pinned. A refused `cudaHostRegister` aborts the startup | Not confirmed; refuted for the placement as written | V3; V6; V7; L4; L9 |
| 2 | The Max-Q gets the same 4,188 slots as the Server Edition | The slot pool is sized MoE-first from `memory_ratio` (0.9) × free VRAM − weights − KV reserve [V7 `cache_budget.py` 55-98; V5]. The free VRAM of the Server Edition run is not published. The empty Max-Q under WSL2 showed 93.86 GiB free [L4]. Slots differ only through the free VRAM, so the count is about equal while the card is empty. At 18:53 another project held 26,336 MiB [L1]. At 20:03 the PRO 6000 showed 0 MiB used, and a Blender process (pid 1733356) was listed on all three cards [L9]. Who uses the card changes over the day | Approximately true, only with the card empty; unconfirmed | V1; V5; V7; L1; L4; L9 |
| 3 | The expert-cache hit share with 4,188 slots is 0.45 or higher on real prompts | No V4.1 hit rate is published: PR #603 and issue #444 report none [V1][V2], and a web search found none. Indirect evidence: in the paper's trace replay, the hit share was 0.61 with LRU and 11% of the V4-Flash pool cached (measured by the FreeToken authors, a different model) [L5]. Matching 40.5 tok/s would need h = 0.53 (hybrid 148.5 GB/s) or 0.61 (122.4 GB/s) at this host's DRAM rate, and only 0.36 at the paper's PRO 6000 host rates (178 + 51.5 GB/s) [L8] | Not confirmed | V1; V2; L5; L8 |
| 4 | `--moe-cpu-layers auto` and the pin budget keep enough layers on the PCIe path | `auto` locks 11 head and tail layers for CPU decode and keeps 29 on the GPU path. The budget is a fixed 40% of RAM, not a measurement; PR #233, which would probe it, is still open [V11]. The PR #233 test host's real ceiling was 0.75-1.0 GiB on 62.8 GiB of RAM [V11]. The maintainer says WDDM caps pinning near 50% of RAM, and that "the only way around it is native Linux" [V8]; a community design note claims the same half-of-RAM cap on Windows [V14]. NVIDIA states that pinned memory under WSL "availability for applications is limited" [V15]. With 11 CPU layers the central estimate is 18.9 tok/s | Mechanism confirmed; "enough" not established | V7; V8; V11; V14; V15; L8 |
| 5 | FreeToken's CPU executor uses AVX-512 on Zen 4 | `pick_isa()` picks the AVX-512 tier at runtime when `avx512f` is present [V7 `common.h` 161-168]. The MXFP4 GEMV has an `avx512f` kernel [V7 `mxfp4.cpp` 31-32, 148-151]. This CPU reports `avx512f`, `avx512bw`, `avx512vl`, `avx512_bf16` and `avx512_vnni` [L1]. The kernel's throughput on this host is unmeasured (`ft bench bw` was not run). Host load average was 22.5-27.2 on 64 logical CPUs at 18:53 and 20:03 [L1][L9], and that load competes with the executor's 32 spinning threads | Confirmed (ISA); rate unmeasured | V7; L1; L9 |
| 6 | Engram rows that miss the 172 GiB page cache cost little on the Hyper-V virtual disk | The premise is wrong. `RowStore` reads rows "straight from checkpoint shard files (io_uring or a pread pool, O_DIRECT)" with "no RAM cache". If `O_DIRECT` is not available, the buffered fallback calls `POSIX_FADV_DONTNEED` "to keep buffered fallback reads out of the page cache" [V7]. So every decode token reads 48 rows from the virtual disk. The captured graph waits for them at Engram layers 1 and 14 [V7 `engram_table.py` 9-19; L10]. Layer 1 leaves about 1/40 of a step (0.7-1.9 ms at 13-34 tok/s) to cover the read (estimate). The random-read latency of the virtual disk was not measured [L1]. A 48k-token prompt is 2.30 M row reads, which takes 11.5-46 s at 200k-50k IOPS (estimate; IOPS unmeasured) | Premise refuted; cost unmeasured | V7; L1; L8; L10 |

## Corrections to the decode arithmetic

The `03-fit-analysis.md` row A reproduces exactly: 66.5 / 21.3 ms → 15.0-46.9 tok/s, central 22.8 [L8]. Each correction below changes it. Rates are in GB/s and times in ms.

| Step | Change | Basis | Low / high time | tok/s range | Central |
|---|---|---|---|---|---|
| 0 | Row A as published: 40 GPU layers, shared expert overlapped with CPU misses, hybrid high 148.5 | `03-fit-analysis.md` | 66.5 / 21.3 | 15.0-46.9 | 22.8 |
| 1 | The shared expert runs before the CPU submit, on the same stream, so it does not overlap the CPU misses | V7 `deepseek_v41/moe.py` line 83: "same stream, so it does not overlap the hybrid decode's CPU work" | 66.5 / 22.6 | 15.0-44.3 | 22.4 |
| 2 | Hybrid high capped by DRAM: 148.5 is 0.99 of the best measured host read (149.6) and 1.09 of the median (135.9). The CPU executor and the GPU's zero-copy gather read the same DRAM [V7 `pinned.py` lines 1-6]. Cap = 0.818 × 149.6 = 122.4, where 0.818 = 119.5 / 146.1 is janit's measured hybrid-to-STREAM ratio | L1; V2 (janit, measured on EPYC Rome + RTX 5090) | 66.5 / 25.2 | 15.0-39.7 | 21.8 |
| 3 | WSL2 pin budget: 29 GPU layers, 11 CPU layers; 4,188 slots cover 37.6% of the GPU-layer pool; hit share 0.376 low (cached fraction), 0.70 high (judgement, between the 0.60 used for 27% coverage and the paper's 0.61 at 11%) | V7; L5; L8 | 76.4 / 29.5 | 13.1-33.9 | 18.9 |
| 3a | As 3 with hit share high 0.60 / 0.80 | L8 | 76.4 / 32.2 ; 76.4 / 26.8 | 13.1-31.1 ; 13.1-37.3 | 18.4 ; 19.4 |
| 3b | As 3, 26,336 MiB held: 2,866 slots, hit share 0.257 / 0.70 | L8 | 80.5 / 29.5 | 12.4-33.9 | 18.2 |
| 3c | As 3 with `--moe-strategy offload` (misses over PCIe only), which `ft bench bw` picks unless CPU-MoE bandwidth exceeds 2 × PCIe gather (ratio here 0.88-2.54, estimate) | V7 `benchbw.py` 16-17, 613-615; L8 | 98.0 / 38.8 | 10.2-25.8 | 14.6 |
| 4 | Pin ceiling at the 63.3 GiB that FreeToken held for Qwen3.8 on this host: 9 GPU layers (all their experts cached), 31 CPU layers | L4; L8 | 96.5 / 42.5 | 10.4-23.5 | 14.4 |
| 4a | Pin ceiling at the 46.84 GiB proven by Strata: 6 GPU, 34 CPU layers | L1; L8 | 102.8 / 45.2 | 9.7-22.1 | 13.5 |

Terms of the step-3 rows: dense weights including the shared expert, 8.523 GB at 654 / 1,150. GPU-layer routed bytes, 3.271 GB: hits at the VRAM rate, misses at the hybrid rate (82.8 low, 122.4 high). CPU-layer routed bytes, 1.241 GB, at 50 / 112. Non-bandwidth time O is 12 / 3. The low set keeps PCIe at 44.1 GB/s. The PRO 5000 is idle in this placement, but the zero-copy gather over mapped host memory under WSL2 was not measured; the survey's 56.7 GB/s is a DMA copy [L1; V7 `pinned.py`].

Not included in the central figures (sensitivities, estimate):

- If the startup probe finds stream memory operations unavailable under WSL2, the CPU executor uses `cudaLaunchHostFunc`. That costs "~30-50us ... 2 calls per MoE layer per decode step" [V7 `cpu_executor.py` line 30], so 2.4-4.0 ms more per token. NVIDIA's WSL guide does not say whether stream memory operations are supported [V15]
- Thermal throttling: the Max-Q fell from 88.1 to 72.1 tok/s at 91 °C on Qwen3.8 (DEF-ENV-12) [L6][L4]. If only the GPU-bound share of the step-3 high set (0.32) slows by that factor, 33.9 becomes 31.6 tok/s
- Shared host: 32 executor threads spin. The source warns that the "spin-barrier degrades badly when oversubscribed" [V7 `cpu_executor.py` line 130]. The host's load average was 22.5-27.2 from other projects [L1][L9]

## Other findings against the entry

- The 40.5 tok/s run is not the current code. PR #603 benchmarked torch 2.11.0+cu130, Triton 3.6.0 and driver 595.91.07 [V1]. `main` moved to torch 2.14.1 / Triton 3.8 in PR #630 (merged 2026-10-10). The re-timing in issue #629 ran on H100 only, and sm_120 was compiled but not timed. On synthetic inputs it measured: V4.1 indexer kernel +28% to +102% (mostly prefill shapes), sparse attention −22% to −54%, `ds_fp4` MoE decode −8% to −18%. Issue #629 has no end-to-end V4.1 re-measurement [V12]
- The host of the 40.5 tok/s run is not consistent across sources. PR #603 states 249 GiB of host RAM [V1]. Issue #444 states "a 96 GB GPU with 499 GiB of host RAM" [V2]. 249 GiB is below the 275 GiB that the same maintainer gives as the requirement [V2]. The CPU of that host is not stated
- Hybrid serving can run slower than offload. Issue #151 (open, community reports, no maintainer reply) measured 0.58 tok/s hybrid against 5.58 offload for V4-Flash on 2x RTX 3090 with TP2. A second commenter measured hybrid 27% slower on an RTX 4090 [V10]
- A WSL2 pinned-memory defect is open: after heavy pinned-allocation churn, host-to-device copies from pinned memory return success but leave zeros (issue #291; driver 591.86, CUDA 13.0). The batch copy path has a probe; the plain copy path has none. Driver 616.92 is untested [V9]
- A WSL2 precedent from the maintainer: DeepSeek V4 Flash on an RTX 5090 with 256 GB under WSL2 ran 27 pinned layers and 16 CPU layers at about 15 tok/s [V8]
- The docs give "two 98 GiB Engram tables" [V4]. The source gives 98 GB values plus 3 GB scales per table [V7 `engram_table.py` line 3]. 2 × 98 GB = 182.5 GiB, which matches the 183 GiB stated in issue #444 [V2]; the docs unit is GB, not GiB
- Free-VRAM accounting beside other processes: PR #583 (draft) fixes inflated free-VRAM readings under native Windows WDDM, where oversubscription pages to shared memory without an error. WSL2 takes the Linux path and was not tested for this [V13]. On this host, E24-H83 showed that oversubscription under WSL2 thrashes without an error and cut decode to 0.55x [L7]
- Confirmed as stated: one GPU per process (`--gpu` takes one device [V5]; "FreeToken pins one CUDA device per process" [V7 `pinned.py`]), so the PRO 5000 has no role. DSpark is "not served" [V4]. DEF-ENV-12 is open [L6]
- Startup stays at an estimated 3-5 min for reading 269 GiB of banks at the 1.19-2.0 GiB/s seen before [L4; V16]. Registering 195 GiB with `cudaHostRegister` is "driver-serialized" [V7 `host_banks.py` line 289]; its duration under WSL2 is unmeasured

## Open checks that decide the entry

1. Real WSL2 pin ceiling on this host: `cudaHostAlloc` in 256 MiB chunks until refusal, as in PR #233 [V11]. If it is at least 195 GiB, the default `auto` layout starts; if not, `FREETOKEN_PIN_BUDGET_GB` must be set lower and decode moves toward 13.5-14.4 tok/s
2. `ft bench bw --model dsv4.1-flash --gpu GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5`: measures the real PCIe gather and the CPU-MoE rates, and reports whether `hybrid` beats `offload` on this host
3. Hit share on real prompts with 4,188 slots over 29 layers: `ft ctl cache` and `/v1/stats` during a decode run [V5]
4. Random-read latency of the virtual disk for 4 KiB reads at queue depth 24-64, which sets the Engram cost per token: `fio` random read on `/home/lab/.cache`

## Sources

Web sources, all read on 2026-10-16. GitHub pages were read through WebFetch summaries. FreeToken docs and source files were fetched raw with `curl -sL --max-time 30` and read in full or by `grep`/`sed` line ranges.

- V1. FreeToken PR #603, support text and vision serving (merged 2026-10-07; benchmark table, hardware, torch 2.11.0, driver 595.91.07) - https://github.com/FlashML-org/FreeToken/pull/603
- V2. FreeToken issue #444 (jason-fxz 2026-10-05: 275 GiB host RAM, 183 GiB Engram, 499 GiB test host; janit 2026-09-11: STREAM 146.1, CPU-MoE 110.3, PCIe gather 26.1, hybrid 119.5 GB/s) - https://github.com/FlashML-org/FreeToken/issues/444
- V3. FreeToken `docs/install.md` - https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/install.md
- V4. FreeToken `docs/models.md` - https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/models.md
- V5. FreeToken `docs/cli.md` - https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/cli.md
- V6. FreeToken README - https://raw.githubusercontent.com/FlashML-org/FreeToken/main/README.md
- V7. FreeToken source at `9b68e0076769650bb51b92f035ec05488b92a4f0` (commit date 2026-10-16T06:23:37Z, from `https://api.github.com/repos/FlashML-org/FreeToken/commits/9b68e00...`), base https://github.com/FlashML-org/FreeToken/blob/9b68e0076769650bb51b92f035ec05488b92a4f0/ - `python/freetoken/engine/engine.py` (681-708, 741-742, 1412-1528), `python/freetoken/engine/cache_budget.py` (55-98), `python/freetoken/moe/host_banks.py` (39-47, 143, 289), `python/freetoken/moe/__init__.py` (10), `python/freetoken/kernel/pinned.py` (1-6), `python/freetoken/models/deepseek_v41/moe.py` (83-84), `python/freetoken/models/deepseek_v41/engram_table.py` (1-20), `python/freetoken/kernel/row_store.py` (3-4), `python/freetoken/kernel/csrc/row_store/row_store_ext.cpp` (1-11, 130-162), `python/freetoken/kernel/csrc/cpu_moe/common.h` (154-180), `python/freetoken/kernel/csrc/cpu_moe/kernels/mxfp4.cpp` (31-32, 146-151), `python/freetoken/moe/cpu_executor.py` (26-34, 130), `python/freetoken/moe/benchbw.py` (16-17, 613-615), `setup.py` (94), `pyproject.toml` (54-57)
- V8. FreeToken issue #443, wsl2 perf degrade (jason-fxz 2026-09-11: WDDM caps pinning at roughly 50% of RAM; 27 pinned + 16 CPU layers; about 15 tok/s) - https://github.com/FlashML-org/FreeToken/issues/443
- V9. FreeToken issue #291, WSL2 pinned H2D copies silently no-op - https://github.com/FlashML-org/FreeToken/issues/291
- V10. FreeToken issue #151, `ft bench bw` picks hybrid but offload is 8.3x faster - https://github.com/FlashML-org/FreeToken/issues/151
- V11. FreeToken PR #233, probe the real WSL pin budget (open) - https://github.com/FlashML-org/FreeToken/pull/233
- V12. FreeToken issue #629, torch 2.14.1 / Triton 3.8 upgrade (closed 2026-10-13; PR #630 merged 2026-10-10) - https://github.com/FlashML-org/FreeToken/issues/629
- V13. FreeToken PR #583, size memory pools against the VRAM other processes leave free on Windows (draft) - https://github.com/FlashML-org/FreeToken/pull/583
- V14. FreeToken issue #529, Windows single-GPU serving design notes (pinning capped at roughly half of RAM, claimed) - https://github.com/FlashML-org/FreeToken/issues/529
- V15. NVIDIA CUDA on WSL User Guide, section 5.1 (pinned system memory "availability for applications is limited"; page last updated 2026-10-12) - https://docs.nvidia.com/cuda/wsl-user-guide/index.html
- V16. FreeToken PR #460 branch document (WSL2 RTX 5090 runs: 14 CPU-decode and 26 GPU-offload layers "matching the WSL pin-budget plan"; expert read 144-151 s) - https://raw.githubusercontent.com/ArqAlice/FreeToken/feat/deepseek-v4_1-flash/docs/deepseek-v41.md
- V17. GitHub issue searches: `https://api.github.com/search/issues?q=repo:FlashML-org/FreeToken+v4.1`, `...+wsl`, `...+dsv41`, `...+pin+budget` (sorted by update date); and a web search for "FreeToken DeepSeek-V4.1-Flash expert cache hit rate RTX PRO 6000 WSL2 tok/s", which returned no relevant page

Local sources (paths relative to `/home/lab/workspace/learning/projects/gpu-benchmark`):

- L1. `reports/research/deepseek-v41/01-rig-survey.md` - PCIe 56.7 GB/s pinned DMA copy, 11.2 GB/s pageable; host read 149.6 best / 135.9 median GB/s; CPU flags; 46.84 GiB proven pin; Hyper-V virtual disk with random-read latency unmeasured; load average at 18:53
- L2. `reports/research/deepseek-v41/03-fit-analysis.md` - entry 3, row A and the bandwidth tiers
- L3. `reports/research/deepseek-v41/02-hybrid-engines.md` - FreeToken section
- L4. `docs/recipes/r11-qwen38-flash-next-freetoken.md` and `logs/e30-freetoken-serve.log` line 15 ("Free memory before loading model: 93.86 GiB"), read with `sed -n 1,120p` and `grep -n -i -E "expert|bank|host|register|slot|memory|offload|wsl"`
- L5. `references/papers/[paper digest] FreeToken.md` - trace-replay miss rates (V4-Flash, 11% cached, LRU miss 39%) and the PRO 6000 host BP 51.5 / BH 178 GB/s, digest of https://arxiv.org/abs/2608.16157; the paper itself was not re-read on 2026-10-16
- L6. `docs/defects.md` DEF-ENV-12 - `grep -n -i "DEF-ENV-12" -A4 docs/defects.md`
- L7. `docs/experiments/quantized-inference-experiments.md` E24-H81 (654 GB/s) and E24-H83 (silent VMM thrash at 0.55x) - `sed -n 1442,1456p` and `sed -n 1483,1492p`
- L8. `logs/deepseek-v41-verify-rank3.log` - every estimate above, written by `python3 -I - <<'EOF' ... EOF 2>&1 | tee logs/deepseek-v41-verify-rank3.log` and one appended run (`tee -a`)
- L9. Commands run at 20:03 CEST on 2026-10-16: `uname -r` → `6.18.54.1-microsoft-standard-WSL2`; `python3 -I -c "import os; ..."` → `SC_PHYS_PAGES × SC_PAGE_SIZE` = 540,312,928,256 B = 503.21 GiB, 40% = 201.28 GiB, "microsoft" in the release string = True; `ulimit -l` → unlimited; `nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv` → PRO 6000 0 MiB used, PRO 5000 5,922 MiB used at 99% and 87 °C; `nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv` → pid 1733356 on all three cards; `ps -eo pid,pcpu,etime,args --sort=-pcpu` → pid 1733356 is `blender -b -P src/scenes.py -- saint`; `cat /proc/loadavg` → 25.00 27.16 27.23; `lsblk -o NAME,LOG-SEC,PHY-SEC,SIZE /dev/sdd` → 512 B logical, 4,096 B physical sectors
- L10. `logs/deepseek-v41-hfapi/config/deepseek-ai_DeepSeek-V4.1-Flash.json` (saved by an earlier step) - `text_config.engram_layer_ids` = [1, 14], `engram_n_heads` 8, `engram_head_dim` 256, `engram_max_ngram_size` 4; read with `python3 -I -c "import json; ..."`

<!-- complete -->
