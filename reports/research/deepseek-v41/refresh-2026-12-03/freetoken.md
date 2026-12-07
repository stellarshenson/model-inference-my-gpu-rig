# FreeToken for DeepSeek V4.1 Flash-1017 - refreshed 2026-12-03

Read on 2026-12-03: the 2026-09-15 note and the 2026-10-16 reports `03-fit-analysis.md`, `04-verify-rank2.md`, `04-verify-rank3.md`. This report adds only what changed since 2026-10-16. Labels: **measured** (by whom), **claimed** (source without method), **estimate** (arithmetic shown).

## Verdict

- **Supported on this rig: yes, with one unproven step.** V4.1 is merged in FreeToken main (PR #603, merged 2026-10-07) and the 1017 checkpoint was served with FreeToken by a user on one RTX 3090 (issue #744, 2026-10-19). No FreeToken run of V4.1 on a 96 GB Blackwell card under WSL2 has been published. The check that decides this rig: `ft serve ... --moe-cpu-layers auto` must print `--moe-cpu-layers auto (pin probe): pinned N MoE layers ... locked M [...]` and reach `API server is ready to serve on 127.0.0.1:1919`.
- **Exact run path** (install from main at `bd210ed`, the first commit with `ft bench serve`):
  ```bash
  git clone https://github.com/FlashML-org/FreeToken.git /home/lab/opt/FreeToken
  cd /home/lab/opt/FreeToken && git checkout bd210ed115744c02e7d4f96d61b1e4b8b34278c1
  uv venv && source .venv/bin/activate && uv pip install -e ".[accel]"   # nvcc 13.2, driver 616.92
  ft bench bw --model dsv4.1-flash --gpu 1                               # calibrates hybrid + locked-fetch split
  ft serve --model /home/lab/models/DeepSeek-V4.1-Flash-1017 \
    --gpu 1 --moe-strategy hybrid --moe-cpu-layers auto --moe-cache-auto \
    --kv-reserve-tokens 8192 --max-running-requests 4 \
    --enable-cache-report --enable-timings-report
  ft bench serve --workload aime --backend openai-chat --bs 1 --output-len 128
  ```
  Checkpoint: `hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir /home/lab/models/DeepSeek-V4.1-Flash-1017` (475.25 GiB on the local NVMe; do not serve from the NAS, whose reads measured 4 MB/s). Run `ft bench bw` before the first serve: without its profile, hybrid fetches at most one expert per layer per step and locked layers fetch nothing.
- **Single-user decode: no measurement on this card; estimate 21 tok/s central (15-39)**, before thermal throttling; 40.52/40.68 tok/s was **measured** on an RTX PRO 6000 Server Edition under native Linux with all 40 layers pinned (PR #603, 2026-10-05), a configuration WSL2 cannot reproduce. Arithmetic under Facts.
- **Concurrency: yes, continuous batching through `--max-running-requests` (default 4).** All running requests form one decode batch each step; `--cuda-graph-max-bs` defaults to the same number; `--max-prefill-length` (default 8192) chunks prefill. Concurrency raises the expert-cache floor, so aggregate throughput rises while per-request decode falls.

## Changes since 2026-10-16

| Date | Change | Evidence |
|---|---|---|
| 2026-10-17 | `deepseek-ai/DeepSeek-V4.1-Flash-1017` released. Config is byte-identical to the pre-1017 repo; 48 shards, 510,296,708,312 B = 475.25 GiB; Engram still the last two shards. Model card reports large agentic gains (Terminal-Bench 4.0 42.3 vs 31.2, HLE 42.6 vs 36.8). | HF API and README, read 2026-12-03 (**claimed** by DeepSeek; sizes **measured** from the API) |
| 2026-10-20 | PR #742 merged (commit `c5b5b72`): `--moe-cpu-layers auto` now measures the pin limit instead of estimating 40% RAM, and locked layers fetch a share of their misses through pinned staging. This supersedes the 2026-10-16 finding that `auto` locks 11 layers by formula and a refused pin aborts. Measured in the PR: Qwen3-30B-A3B, 20 locked layers, 78.0 tok/s versus 53.7 with `--moe-locked-fetch 0`; Flash-Next IQ3_XXS on a 32 GiB pin cap, 89.0 tok/s with 10 locked versus 90.0 with every bank pinned. | PR #742 page, read 2026-12-03 (**measured** by the PR author) |
| 2026-10-21 to 2026-11-23 | Releases v0.2.0 (2026-10-21), v0.2.1 (2026-10-26), v0.2.2 (2026-11-09), v0.2.3 (2026-11-23). | GitHub releases API, read 2026-12-03 (**measured**) |
| 2026-11-06, 11-20 | Hybrid CPU-MoE decode work: PR #866 gives only the CPU-computed routes work items; PR #916 splits CPU work by expert when tokens share one. Both affect concurrency and locked layers. | GitHub search, read 2026-12-03 (**measured** from titles/dates) |
| 2026-11-14 | PR #890 merged: V4.1 GGUF serving (llama.cpp `deepseek41` layout, text only), naming `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`. The UD-Q3_K_XL, UD-Q4_K_XL and UD-Q8_K_XL files are refused (MXFP8 Engram tables); the Engram table streams from `per_layer_token_embd`. | PR #890 body and `docs/models.md`, read 2026-12-03 (**measured** from source/docs) |
| 2026-11-19 | PR #920 merged: `fp8_ds_mla` and `nvfp4_ds_mla` KV formats for V4/V4.1; V4.1 uses `nvfp4_ds_mla` and `auto` picks it. | PR #920 title, docs, source, read 2026-12-03 (**measured** from source) |
| 2026-11-25 | PR #952 opened (updated 2026-12-03): multi-GPU `--tp N` infrastructure. Not merged. V4.1 expert banks still raise `NotImplementedError("DeepSeek-V4.1 expert banks support TP=1 only")`. | PR #952 page and `models/deepseek_v41/weight.py:216`, read 2026-12-03 (**measured** from source) |
| 2026-11-30 | PR #967 opened: split-K GEMV for `hc_pre`/`hc_head`. On an RTX 5090, C=1 22.3 to 22.3 tok/s, C=4 37.4 to 42.2 (+13%), C=8 46.4 to 50.7 (+9%); the V4.1 gate path was not tested on a V4.1 checkpoint. Not merged. | PR #967 page, read 2026-12-03 (**claimed** by the author) |
| 2026-12-03 | PR #974 merged (main `bd210ed`): `ft bench serve`, the standard end-to-end prefill/decode benchmark. Absent from v0.2.3. | Git log and `docs/cli.md`, read 2026-12-03 (**measured**) |
| 2026-10-19 | Issue #744: 1017 served with FreeToken nightly `0.1.3+g8f49e0af9` on an RTX 3090 24 GB, 2x EPYC 7742, 1 TB DDR4-2666, hybrid, 22-24 tok/s fast mode (10.6-13 slow when a foreign thread occupies a CPU-MoE pool core). Issue #745: 1017 FP8 fails to load on Desktop 0.2.0-beta.23 / engine 0.1.3 (RTX 6000D 83.6 GiB) with a `PyObjectSlot.h` interpreter assert; open, the maintainer asked for the engine log, no follow-up. | Issues #744 and #745, read 2026-12-03 (**measured** by the reporters) |
| - | No FreeToken V4.1 result on a 96 GB Blackwell card since 2026-10-16 was found. The closest new numbers are one L20 48 GB at 25.7 tok/s hybrid (2026-10-16 09:00 UTC, pre-1017 checkpoint) and one RTX 3090 24 GB at 23.9 tok/s (2026-10-19, 1017). | `lcz.me` post and issue #744, read 2026-12-03 (**measured** by the posters) |

## Facts

### Checkpoint and support

- The 1017 repo was created 2026-10-17 02:40:38Z. Revision `1bae0e1088993b9b82de08f59de5be5a34e42170` is the initial commit (2026-10-17 05:46:55Z); current main is `08c8657f` (2026-11-10). 84 files, 48 shards, 510,296,708,312 B (**measured** from the HF API, read 2026-12-03).
- The local archive `/mnt/nas-shared/models/deepseek-ai--DeepSeek-V4.1-Flash-1017` has 48 shards, `config.json` with sha256 `8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879` equal to the 1bae0e config, and `inference/config.json` present (**measured** on the archive, 2026-12-03). The two Engram shards are 101,535,150,936 B and 101,537,926,640 B = 189.13 GiB in total.
- V4.1 support is merged: PR #603 `feat(deepseek-v41): support text and vision serving`, merged 2026-10-07T07:15:12Z, merge commit `127c8566`. PR #460 (from the `ArqAlice/FreeToken` fork) remains open, last updated 2026-10-09, superseded (**measured** from the GitHub API, read 2026-12-03).
- The known-good table in `docs/models.md` still lists `deepseek-ai/DeepSeek-V4.1-Flash`, not `-1017`. Issue #744 shows that the 1017 checkpoint loads and serves on the 0.1.3 nightly; issue #745 is an unresolved load failure on the Desktop bundle, with no engine log posted (**measured** from the issue text, read 2026-12-03).
- The checkpoint is accepted directly from the HF shard layout; the `inference/config.json` subdirectory must be kept. `scripts/checkpoint_diagnose/diagnose.py <local dir>` reads only headers and reports whether a load failure belongs to FreeToken or the checkpoint (**claimed** by the docs, 2026-12-03).
- Engram: 12 tensors, all in shards 47 and 48 (`layers.1.*` in 47, `layers.14.*` in 48) (**measured** from `model.safetensors.index.json` at 1bae0e). FreeToken does not load the 188.83 GiB into RAM: `EngramDiskTable` maps each table as one `RowStore` extent and reads 24 rows per table per token through io_uring or a pread pool with `O_DIRECT`, deduplicating duplicates. Row is 264 B (256 FP8 values plus 8 e8m0 scale bytes), so 48 rows = 12,672 B per token. The two scale tensors (about 6 GiB) stay host-resident; staging is bounded pinned memory, one buffer set for graphs and two alternating for eager (**measured** from `models/deepseek_v41/engram_table.py` and `kernel/row_store.py`, read 2026-12-03). The Engram shards must stay on the local NVMe; the NAS read collapse (4 MB/s) would make every token's row reads slow.

### MoE flags and the WSL2 pin cap

| Need | Flag or fact (default) |
|---|---|
| Strategy | `--moe-strategy {auto,fused,offload,cpu,hybrid}`; `auto` resolves to `offload` for MoE |
| Expert cache | `--moe-cache-auto` (default for offload/hybrid), or `--moe-cache-size` slots / `--moe-cache-rate` fraction / `--moe-cache-mem` bytes, mutually exclusive; `--moe-cache-scope unified|per-layer`; `--moe-cache-split equal|profile:<path>` |
| KV floor before the cache | `--kv-reserve-tokens` (8192) |
| CPU layers | `--moe-cpu-layers` (`3,7,11`, a count, a fraction, or `auto`); `auto` is the WSL path |
| Hybrid split | `--moe-hybrid-max-fetch` (`auto` from `ft bench bw`); `--moe-locked-fetch` (`auto` = p/(2p+c) per layer); `--moe-locked-max-fetch` (8 rows per bank per step) |
| Observability | `--moe-collect-stats`, `--decode-log-interval` (40) |
| CPU workers | `--moe-cpu-threads` (physical cores) |

- The WSL cap is still computed as 40% of physical RAM: `_pin_budget_bytes` returns 0.4 x `SC_PHYS_PAGES` when `microsoft` is in the kernel release (503.2 GiB here gives 201.3 GiB), unless `FREETOKEN_PIN_BUDGET_GB` is set (**measured** from `engine/engine.py`, read 2026-12-03).
- A plain offload/hybrid boot without `--moe-cpu-layers` still stops before loading a bank when the 268.95 GiB of banks exceed that budget (`_check_pin_budget`). With `--moe-cpu-layers auto`, `pin_probe_enabled` instead loads the banks unpinned, pins layer by layer from the middle out until `cudaHostRegister` fails, gives back `FREETOKEN_PIN_PROBE_MARGIN_GB` (3 GiB under WDDM by default), and `mlock`s the rest. Pinned layers keep a device address; locked layers do not and decode on the CPU executor (**measured** from `engine/engine.py`, `moe/host_banks.py`, `moe/expert_banks.py`, read 2026-12-03).
- The probe is used only where pinning is known to be capped and `FREETOKEN_PIN_BUDGET_GB` is unset, the checkpoint is not FTW, formats are not mixed, and the CPU executor can serve the quant. For V4.1 (`ds_fp4`, act_block 32) it can (**measured** from source).
- Under hybrid, a locked layer keeps GPU slots of its own pool and each step fetches `p/(2p+c)` of its misses through pinned staging, computing the rest on CPU. With this host's tiers (PCIe 44.1-56.7 GB/s, CPU 50-112 GB/s) that share is 25-32%. With `--moe-strategy offload`, locked layers decode on CPU with no fetch. Split residency disables MoE prefill overlap because locked layers prefill through synchronous pageable copies (**measured** from source and `docs/models.md`, read 2026-12-03).
- No flag raises the driver's pin cap. The choices are: measure it with `auto`; fix a lower budget with `FREETOKEN_PIN_BUDGET_GB` (then a refused pin is fatal); choose layers explicitly with `--moe-cpu-layers`; turn off fetching with `--moe-locked-fetch 0`; or move every bank to OS-locked memory with `--moe-strategy cpu`, which is slower here because host DRAM is the bottleneck. `FREETOKEN_PIN_PROBE_MARGIN_GB` changes the safety margin, not the cap.
- Operational risk: issue #744 measured hybrid decode halving (23 to 11 tok/s) whenever any runnable foreign thread shared a logical CPU with a pinned spinning CPU-MoE worker; `FREETOKEN_CPU_MOE_SPIN=0` was slower in both modes, and `FREETOKEN_CPU_MOE_FLAG_SYNC=0` was always slow. The fix was CPU affinity fencing of every other service. This workstation runs other projects, so fence the server's CPU pool or accept the slow mode (**measured** by the reporter, 2026-10-19).

### Concurrency and API surface

- The scheduler is continuous: each step takes `PrefillManager.schedule_next_batch(...)` if any prefill is pending, else `DecodeManager.schedule_next_batch()`, which returns every running request as one decode batch. Admission is limited by `TableManager` slots (`--max-running-requests`, default 4) and KV pages; prefill is chunked by `--max-prefill-length` (8192) / `--max-extend-tokens` (**measured** from `scheduler/scheduler.py`, `scheduler/decode.py`, `scheduler/prefill.py`, read 2026-12-03).
- `--cuda-graph-max-bs` defaults to `None`, then resolves to `max_running_req` (clamped by free memory and the DSV4 path), so the default graphs cover bs 1-4 (**measured** from `engine/engine.py` 2048-2049 and `server/args.py`, read 2026-12-03).
- The docs state that N concurrent requests use almost N times as many experts per step, raising the cache floor and the miss rate. Issue #964 measured this on Qwen3-30B-A3B (hit rate 65.7% at C=1, 63.5% at C=2 with the same cache) and shows the engine admitting request pairs and prefilling them together (**measured** by the reporter, 2026-11-28).
- Both benchmark surfaces exist: `POST /v1/completions` and `POST /v1/chat/completions` (`server/openai_api.py` 125 and 133), plus `/v1/messages` and `/v1/responses`. `ft bench serve` defaults to `--backend openai` = `/v1/completions`; `--backend openai-chat` = `/v1/chat/completions`, which applies the chat template. For V4.1 the docs warn that a raw prompt may not stop on its own, so a chat-template run or `--ignore-eos` with a fixed `--output-len` is the comparable surface (**measured** from source and `docs/cli.md`, read 2026-12-03).
- On the one published FreeToken V4.1 concurrency run (L20 48 GB, 1007 GB RAM, pre-1017 checkpoint), the engine reached about 100 tok/s at C=16 against 23 at C=1 at its steady state, while the client aggregate was 53.5 tok/s; the GPU was 0% utilized at C=1 because the CPU was the bottleneck (**measured** by the poster, 2026-10-16).

### Decode estimate for this rig

Terms: routed bytes per token 4.512 GB (6 experts x 40 layers x 18.80 MB), dense 8.523 GB, per-layer routed 0.1128 GB. Rates from the rig survey: VRAM 654 / 1,150 GB/s; pinned PCIe 44.1 / 56.7 GB/s; CPU 50 / 112 GB/s. Case: the probe pins 29 layers and locks 11 (the old 40% formula's split), hit share 0.376 low / 0.70 high (estimate), locked fetch 32% low / 25% high, non-bandwidth time O 12 / 3 ms.

| Set | Low-set arithmetic, ms | Low tok/s | High-set arithmetic, ms | High tok/s | Central |
|---|---|---:|---|---:|---:|
| 29 pinned, 11 locked | 13.03 dense + 1.88 hits + 24.65 misses + max(8.98 fetch, 16.90 CPU) + 12 = 68.46 | 14.6 | 6.18 dense + max(1.99, 8.02) + max(5.49, 8.30) + 3 = 25.50 | 39.2 | **21.3** |

Central = 2,000 / (T_low + T_high). The probe result moves the split and therefore the central estimate between roughly 16 and 23 tok/s: fewer pinned layers shift 0.1-0.3 GB per token from VRAM to the locked fetch/CPU path, but the fetch split offsets most of it (PR #742 measured 89.0 with 10 locked versus 90.0 with all pinned on a 32 GiB cap). Sustained load on the Max-Q may repeat DEF-ENV-12 (Qwen3.8 fell 88.1 to 72.1 tok/s at 91 C); applied to the GPU-bound share this estimate falls to about 20 tok/s. All rows are **estimates**; no run exists on this card.

Reference points: 40.52 / 40.68 tok/s **measured** on RTX PRO 6000 Server Edition 96 GiB, 249 GiB host RAM, native Linux, all 40 layers pinned, batch 1, CUDA graph, 128 output tokens (PR #603, 2026-10-05); 22-24 tok/s fast mode **measured** on RTX 3090 24 GB with 1 TB DDR4-2666, 1017 checkpoint, hybrid (issue #744, 2026-10-19); 25.7 tok/s **measured** on one L20 48 GB, hybrid, pre-1017 checkpoint (lcz.me, 2026-10-16).

## Open questions

1. WSL2 pin-probe outcome on this host: how many of the 40 layers get pinned, and what the locked count does to decode. Check the first-boot line `--moe-cpu-layers auto (pin probe): pinned N MoE layers (X GiB) in ...s, locked M [...]` and `ft ctl stats`.
2. Whether current main (0.2.3+) loads this exact 1017 revision under WSL2 on the Max-Q; issue #745 is open and #744 used an older nightly. Check `PYTHONPATH=python python scripts/checkpoint_diagnose/diagnose.py /home/lab/models/DeepSeek-V4.1-Flash-1017` before the first boot.
3. Real single-user decode on sm_120 under WSL2. Check `ft bench serve --workload aime --backend openai-chat --bs 1 --output-len 128` and `--workload random --input-len 8192` for prefill.
4. Whether `ft bench bw --model dsv4.1-flash` on this host recommends hybrid over offload at the resulting cache size, and the measured locked-fetch fractions.
5. Engram random-read latency of the local NVMe and whether stream memops work under WSL2, so the fill uses `wait-sync` or falls back to launch-gating. Check the boot line `Engram disk backend: ..., wait-sync|launch-gating` and the first TTFT.
6. Whether the `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` variant (399.52 GiB, 48 shards, created 2026-10-30, NVFP4 experts group_size 16, modelopt producer) loads in FreeToken. It is not in the known-good table, and the V4.1 model config hardcodes `expert_quant="ds_fp4"`; no run found.
7. Whether the Max-Q throttles at 91 C under a sustained V4.1 decode run (DEF-ENV-12), and how much of the estimate that removes.
8. Whether CPU-MoE spin contention (issue #744) harms this shared host; if so, fence the other services off the pool's CPUs.

## Sources

All web sources were read on 2026-12-03. GitHub API responses were read on 2026-12-03; source code was read from a shallow clone at `bd210ed115744c02e7d4f96d61b1e4b8b34278c1` (2026-12-03).

- FreeToken repository and releases - https://github.com/FlashML-org/FreeToken ; https://api.github.com/repos/FlashML-org/FreeToken/releases
- PR #603, V4.1 text and vision serving (merged 2026-10-07; benchmark table) - https://github.com/FlashML-org/FreeToken/pull/603
- PR #460, earlier V4.1 branch (open, superseded) - https://github.com/FlashML-org/FreeToken/pull/460
- PR #742, pin probe and locked-layer fetch (merged 2026-10-20) - https://github.com/FlashML-org/FreeToken/pull/742
- PR #890, V4.1 GGUF serving (merged 2026-11-14) - https://github.com/FlashML-org/FreeToken/pull/890
- PR #920, DeepSeek V4/V4.1 KV formats (merged 2026-11-19) - https://github.com/FlashML-org/FreeToken/pull/920
- PR #952, multi-GPU support (open) - https://github.com/FlashML-org/FreeToken/pull/952
- PR #967, `hc_pre` split-K GEMV (open; 5090 C=1/C=4/C=8 numbers) - https://github.com/FlashML-org/FreeToken/pull/967
- PR #974, `ft bench serve` (merged 2026-12-03) - https://github.com/FlashML-org/FreeToken/pull/974
- Issue #444, V4.1 model request and the 40.5 tok/s run - https://github.com/FlashML-org/FreeToken/issues/444
- Issue #744, 1017 hybrid decode on RTX 3090 and the CPU-pool contention - https://github.com/FlashML-org/FreeToken/issues/744
- Issue #745, 1017 FP8 load failure on Desktop 0.2.0-beta.23 - https://github.com/FlashML-org/FreeToken/issues/745
- Issue #964, route cache bias; the C=1/C=2 admission measurements - https://github.com/FlashML-org/FreeToken/issues/964
- Issue #79, 2026 roadmap - https://github.com/FlashML-org/FreeToken/issues/79
- Docs at main and at v0.2.3: models, CLI, install, decode - https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/models.md ; https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/cli.md ; https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/install.md ; https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/performance/decode.md ; https://raw.githubusercontent.com/FlashML-org/FreeToken/v0.2.3/docs/models.md
- Source at `bd210ed`: `engine/engine.py`, `moe/host_banks.py`, `moe/expert_banks.py`, `moe/locked_fetch.py`, `models/deepseek_v41/engram_table.py`, `models/deepseek_v41/config.py`, `models/deepseek_v41/weight.py`, `kernel/row_store.py`, `scheduler/scheduler.py`, `scheduler/decode.py`, `scheduler/prefill.py`, `server/args.py`, `server/openai_api.py` - https://github.com/FlashML-org/FreeToken/tree/bd210ed115744c02e7d4f96d61b1e4b8b34278c1
- HF model API, 1017 (files, sizes, revisions) - https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1017?blobs=true ; https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/revision/1bae0e1088993b9b82de08f59de5be5a34e42170
- HF model API, pre-1017 repo - https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash?blobs=true
- 1017 README and config - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
- 1017 safetensors index - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/1bae0e1088993b9b82de08f59de5be5a34e42170/model.safetensors.index.json
- nvidia NVFP4 variant API - https://huggingface.co/api/models/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4?blobs=true
- L20 48 GB FreeToken V4.1 benchmark post (2026-10-16 09:00:19Z) - https://lcz.me/topic/2356?lang=zh-CN
- Local archive and rig state: `/mnt/nas-shared/models/deepseek-ai--DeepSeek-V4.1-Flash-1017` (48 shards, config hash), `nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu` (PRO 6000 index 1: 64 MiB used), `df -h /home/lab/.cache` (1.1 TB available), `free -g` (503 GB total, 398 GiB available), read 2026-12-03

<!-- complete -->
