# DeepSeek V4.1 Flash - adversarial check of shortlist entry 2

Research step 04 of the DeepSeek V4.1 Flash workflow, dated 2026-10-16. It checks shortlist entry 2 of `03-fit-analysis.md`: vLLM nightly `5555a2d8` with the `vllm-exl3` plugin and the diffbot recipe patches, serving the diffbot EXL3 3.0 bpw pack at tensor parallel 2 (TP2) on the RTX PRO 6000 Max-Q (nvidia-smi index 1) and the RTX PRO 5000 72GB (index 2). No inference engine was installed, downloaded or started. New local work: two short zero-copy read benchmarks on indices 1 and 2, a CUDA device-attribute query, read-only Docker queries, and the arithmetic in `logs/deepseek-v41-verify-rank2/estimate.log`.

The user request relayed to this workflow is "no 2bit". This entry serves 3.0 bpw experts and complies. Two 2-bit options that touch this stack stay excluded: diffbot's withdrawn 2.0 bpw pack (repository revision `28b7ab71`) and the plugin's cold-expert pack option `EXL3_HOST_COLD_PACK`, which defaults to 2 bits [D9].

Number labels: **measured** (by whom, on which hardware), **claimed** (stated by a source without a published method), **estimate** (derived here; the arithmetic is shown). Codes D, V, N, X are web sources read on 2026-10-16; L codes are local files and commands. Both lists are at the end.

## Verdict

**Weakened.** The engine and the pack run on sm_120 cards (measured by diffbot on 2x RTX PRO 6000 Max-Q), and the placement can be re-sized. The published recipe does not run unmodified on this host, the rank budget is smaller than the entry assumed, and the cold-expert read rate is lower. The corrected central decode estimate is 23.3 tok/s (15.2-50.6), down from 30.0 (20.2-58.2).

- **Recipe does not run as published on this host** - it builds and serves through `docker run`, and this container's Docker socket is a proxy that drops output after a connection upgrade, renames containers and resolves bind mounts on the daemon side [L5][L6]; the stack must be rebuilt in a native venv from the published wheel and patches
- **Two host-pointer aliases are invalid under WSL2** - the plugin patch (cold experts) and `sitecustomize.py` (host embedding table) pass the host address of `cudaHostRegister`'d memory to CUDA kernels as a device address; on both cards here `cudaDevAttrCanUseHostPointerForRegisteredMem` is 0 and `cudaHostGetDevicePointer` returns a different address (measured here) [L9][N2]; two code changes are needed before the stack can address its cold experts
- **The rank holds fewer experts** - with the publisher's measured non-expert footprint (23.7-24.1 GiB per rank), a 61.6 GiB rank holds 37.5-37.9 GiB of experts (39.5-39.9% hot), not 44 GiB (46%); 46% needs a text-only, no-DSpark, about 256K-token configuration (estimate)
- **Cold reads do not reach the 28.8 GB/s copy rate** - zero-copy reads measured 22.3-23.3 GB/s on the PRO 5000 while another process loaded it, 43-50 GB/s on the idle PRO 6000 (76-88% of its copy rate); the publisher's own cold kernel reads at about 22-25 GB/s on x16 links (claimed); the redo uses 11-22 GB/s for the PRO 5000 rank
- **Decode, redone** - 23.3 tok/s central (15.2-50.6) at the entry's hit shares; 33.3 if a plan built from this host's own traffic reaches hit share 0.90-0.95; 16.0 for traffic unlike the plan; 21.0 while the other project holds 25.7 GiB on the PRO 6000
- **Standing against the shortlist** - 23.3 tok/s is 0.5 tok/s above entry 3 (FreeToken on the PRO 6000 alone, 22.8 central), which runs merged code on one card
- **Not confirmed** - TP2 start of this stack under WSL2; 206-222 GiB pinned under WSL2 (46.84 GiB proven); the hit share of a re-sized plan (the routing counts behind the published plans are not published)

## Claims of entry 2, checked

| # | Claim in 03-fit-analysis | Finding | Status | Source |
|---|---|---|---|---|
| 1 | The diffbot planner can re-size the hot/cold sets for a 61.6 GiB rank, and the hottest 46% of experts serve 75-85% of expert reads | `make_plan.py` takes any cold percentage, so re-sizing is supported. The routing counts behind the published plans are not included ("the plan files list expert ids only"); a new plan needs counts collected on this host with `EXL3_EXPERT_STATS` (the patch says eager mode only; the plans README says it works with CUDA graphs). At the publisher's footprint the rank holds 39.5-39.9% of experts, not 46%. No source gives the read share of the hottest 40-47%. Published shares with 30% cold: 2.4% of decode routings on the matched agentic traffic, 1.1-4.6% on matched synthetic traffic, 11-24% and 16.8% on unmatched traffic (measured by diffbot). A calibrated distribution model puts the cold share at 54% cold at 5-15% for a matched plan and 22-47% for unmatched traffic (estimate) | Not confirmed; the 46% figure needs trims | [D3][D6][D7][D9][L10] |
| 2 | vLLM + `vllm-exl3` starts TP2 under WSL2 on a 96 GB + 72 GB pair | No WSL2 run published. The pinned nightly exists as a wheel (`vllm-0.31.1rc1.dev376+g5555a2d8f`, x86_64) and as an image. The recipe's Docker build and serve scripts do not work through this container's socket proxy. The cold-expert and embedding aliases use host addresses that are not device addresses on this host. vLLM disables pinned memory and UVA under WSL2 unless `VLLM_WSL2_ENABLE_PIN_MEMORY=1`. vLLM TP2 on an asymmetric pair under WSL2 has started on this host before (vLLM 0.24.0, PRO 4000 + PRO 6000, rounds E23-H75 and E24-H85) | Not confirmed; refuted for the unmodified recipe | [D4][D5][D9][D10][V1][V2][V7][X1][L4][L5][L9] |
| 3 | WSL2 pins about 205 GiB | Corrected need: 206-222 GiB pinned (cold experts 101.0-114.8 + INT4 Engram 103.29 + embedding 1.2 + drafter cold experts 2.2 with DSpark), split across two processes of about 103-111 GiB each (estimate). Proven on this host: 46.84 GiB in one `cudaHostRegister` (Strata). A 1 GiB `cudaHostRegister(Portable|Mapped)` succeeded on both cards today | Not confirmed | [D3][D9][V5][L1][L9] |
| 4 | vLLM source claims a WDDM cap of roughly 50% of physical RAM | Confirmed as text in vLLM at `5555a2d8` (`vllm/platforms/cuda.py`): "Windows (WDDM) enforces a hard system-wide cap of roughly 50% of physical RAM on pinned memory". vLLM prints it only for `--cpu-offload-gb` with CUDA graphs, which this recipe does not use. NVIDIA's WSL guide states only that pinned-memory "availability for applications is limited", with no figure. The Windows host's physical RAM is not visible from WSL2 (503.2 GiB inside the VM) | Confirmed as a claim; its truth is not established | [V1][N1][L1] |
| 5 | Cold-expert UVA reads on the PRO 5000 rank reach the 28.8 GB/s x8 copy rate | Refuted. Zero-copy reads from registered host memory measured 22.3-23.3 GB/s (all 110 SMs) on the PRO 5000 while another project's Blender process ran on it, against 28.6-28.8 GB/s copy-engine rate in the same process; on the idle PRO 6000, 43.1-50.1 GB/s against 49.9-55.4 GB/s. The publisher's patch states that the cold kernel reads "over PCIe with SM loads (~22-25 GB/s)" where copy engines reach 56 GB/s per GPU | Refuted | [D9][L9] |
| 6 | 80 all-reduces per token cost 5.9-12 ms | Count confirmed: the V4.1 decoder layer in vLLM reduces the attention output and the MoE output, 2 per layer × 40 layers. Cost: 74 µs floor from 16 KiB to 1 MiB (measured, E23-H74) and about 83 µs per call implied by vLLM TP2 decode with CUDA graphs on this host (E23-H75: 8.97 ms per token against a 4.3 ms half-model share, 56 calls; estimate). That gives 5.9-6.7 ms; the 12 ms bound has no measurement behind it | Holds, range narrowed to 5.9-6.7 ms | [V4][L4] |
| 7 | diffbot's 74.4 tok/s includes DSpark, which the estimate excludes | Confirmed: test setup "CUDA graphs and DSpark speculative decoding with 5 draft tokens", mean acceptance 4.07 tokens per step. Also: 74.4 tok/s (2K synthetic prompt) used the agentic plan, under which synthetic prompts route 11-24% to cold experts; the previous plan measured 123.8 tok/s on the same benchmark. Host: Threadripper PRO 9995WX, 503 GiB RAM; OS not stated (the recipe requires Docker with the NVIDIA container toolkit and `/proc/sys/vm/drop_caches`, so Linux) | Holds | [D1][D3][D8] |
| 8 | KL 0.0545 (AtomicChat protocol) still applies after the re-plan | Partly supported. The KL was measured "as served" with `SPEC=none`, a 512K window, the host-expert plan and every `THOR_*` hook; changing between two 30%-cold plans moved neutral-text KL from 0.0540 to 0.0541 (measured by diffbot). No measurement exists with 53-60% of experts on the cold path. It applies only if the cold experts stay at 3.0 bpw (no `EXL3_HOST_COLD_PACK`) | Holds with a condition | [D1][D8][X2] |

## Corrections to entry 2

| Item | 03-fit-analysis | Corrected | Label | Source |
|---|---|---|---|---|
| Non-expert VRAM per rank | 8 GiB dense and draft + 9.6 GiB KV, graphs and workspace = 17.6 GiB | 10.56 GiB weights (77 GiB weights per GPU minus 66.44 GiB of hot experts) + 13.18-13.54 GiB KV, graphs, activations and contexts (peak 94,725-95,093 MiB minus the 2.5 GB side process minus 77 GiB) = 23.7-24.1 GiB at the publisher's defaults | estimate from figures measured and claimed by diffbot on 2x RTX PRO 6000 Max-Q | [D3][D8] |
| Experts per rank, hot share | 44 GiB, about 46% | 37.5-37.9 GiB, 39.5-39.9% at defaults; 41.7-44.4 GiB, 44.0-46.8% with `VISION=0`, `SPEC=none` and about 256K context | estimate | below |
| Cold experts in pinned host RAM | about 102 GiB | 114.1-114.8 GiB at defaults; 101.0-106.4 GiB trimmed | estimate | below |
| Pinned host total | about 205 GiB | 206-222 GiB; host RAM total about 274-288 GiB (publisher's "about 230 GiB" at 30% cold plus 44-58 GiB more cold experts) | estimate | [D1][D3] |
| Dense bytes per token | 8.523 GB | 7.861 GB: the recipe serves an FP8 lm_head (`THOR_FP8_LMHEAD`), half of the 1.324 GB BF16 head, and keeps the embedding table in host RAM | estimate | [D3][L2] |
| Cold read rate, PRO 5000 rank | 27.6-28.8 GB/s | 11-22 GB/s | estimate from rates measured here and claimed by diffbot | [D9][L9] |
| All-reduce time per token | 5.9-12 ms | 5.9-6.7 ms | estimate from measurements on this host | [L4] |
| Decode, central (range) | 30.0 (20.2-58.2); 28.1 with 25.7 GiB held | 23.3 (15.2-50.6); 21.0 with 25.7 GiB held | estimate | [L10] |
| First-boot startup | disk floor 79-101 s plus tens of minutes of compile and autotune (over 50 min reported) | 430-480 s from start to ready with empty kernel caches (measured by diffbot, FlashInfer autotune off in `serve.sh`); the over-50-minute report is FlashInfer autotune on 8x RTX PRO 6000 (xzwgit), which this recipe disables; 1M-token `max_model_len` took 1,002 s on TP8 (measured by Lei-010); the 79-101 s disk floor (332.1 GB at 3.3-4.2 GB/s) still applies; the venv and kernel builds are not timed | measured by others; estimate here | [D3][D4][D8][V8][L1] |
| Context | not stated | publisher default 1M tokens with a 4.25 GiB fp8 KV cache (1,071,558 tokens); the trimmed rank budget assumes about 256K | claimed by diffbot; estimate | [D3][D4] |
| Checkpoint | 309.3 GiB | 332,126,489,431 B = 309.32 GiB at revision `6062be5f` (2026-10-15); Engram shards 55-56 = 103.29 GiB | measured from the Hugging Face API | [D2] |

## VRAM budget per TP rank, redone

The rank size stays at 61.6 GiB: the PRO 5000's 71.67 GiB at the 90% fill limit, minus 2 GiB for the display and 0.9 GiB already in use [L1][L2]. Both ranks load the same expert plan, so the smaller card sets the size [D6].

| Component per rank | Publisher, 2x 96 GB (30% cold) | Here, defaults | Here, trimmed | Basis |
|---|---:|---:|---:|---|
| Non-expert weights (dense FP8 shard, drafter, vision 0.77 GiB) | 10.56 | 10.56 | 6.7-9.4 | "about 77 GiB of VRAM holds model weights" per GPU [D3] minus 189.84 × 0.70 / 2 = 66.44 GiB of hot experts [L3]; trimmed: `VISION=0` frees about 1.2 GB (1.12 GiB) per GPU [D3], `SPEC=none` frees 0-2.7 GiB (drafter shards 52-54 total 5.43 GiB [D2], halved; upper bound) |
| KV, CUDA graphs, activations, CUDA and NCCL contexts | 13.18-13.54 | 13.18-13.54 | 10.4 | peak 94,725 / 95,093 MiB in use including a 2.5 GB side process, 512K window, 4 GiB KV [D8]; trimmed: KV for about 256K tokens instead of 814K frees 2.74 GiB (4 GiB × 256/814 = 1.26 GiB kept) |
| Non-expert total | 23.7-24.1 | 23.7-24.1 | 17.2-19.9 | sum |
| Routed experts in VRAM | 66.44 | 37.5-37.9 | 41.7-44.4 | rank size minus non-expert total |
| Share of the 189.84 GiB expert pool in VRAM | 70% | 39.5-39.9% | 44.0-46.8% | × 2 / 189.84 |
| Cold experts in pinned host RAM | 56.95 | 114.1-114.8 | 101.0-106.4 | 189.84 minus both ranks' hot experts |

Values in GiB unless stated; source of the arithmetic: `logs/deepseek-v41-verify-rank2/estimate.log` [L10].

- The PRO 6000 alone could hold more, but a TP2 plan is one expert list for both ranks [D6]
- While the other project's Blender process held 5,922 MiB on the PRO 5000 (19:55-20:06), the rank would be about 56.7 GiB and its SMs time-shared (see the observed state below)
- vLLM at `5555a2d8` refuses to start when a card's free memory is below `total × gpu_memory_utilization`; the recipe's `UTIL=0.92` asks 87.9 GiB on the PRO 6000, so `UTIL` must drop to about 0.73 while another process holds 25.7 GiB there; the KV size is fixed by `--kv-cache-memory`, so a lower `UTIL` does not shrink it (estimate from the source) [V3][D4]

## Cold-expert read rate on this host

The cold experts stay in pageable host buffers registered with `cudaHostRegister(Portable|Mapped)` and are read in place by GPU kernels [D9]. This check measured that access path on both cards with a 1 GiB registered buffer, addressed through the pointer from `cudaHostGetDevicePointer`.

| Card, link | Device attribute 91 `CanUseHostPointerForRegisteredMem` | Host pointer = device pointer | Zero-copy, `torch.sum` all SMs, 1 GiB | Zero-copy, 48 reads of 6.64 MB | Zero-copy, Triton streaming read, 8 / 32 / all blocks | Copy engine, same buffer | Load on the card |
|---|---:|---|---:|---:|---|---:|---|
| PRO 6000 (index 1), Gen5 x16 | 0 | no | 45.84-45.89 | 43.09-43.27 (0.154 ms per read) | 47.8-48.7 / 49.3-49.6 / 49.3-50.1 | 49.88-55.44 | none (0 MiB used) |
| PRO 5000 (index 2), Gen5 x8, run 1 (20:03:33) | 0 | no | 22.32-23.25 | 22.18-22.92 (0.29-0.30 ms) | - | 28.64-28.73 | Blender at 99%, 5,922 MiB |
| PRO 5000, Triton run (20:04:07) | - | - | - | - | 11.8-14.9 / 11.8-14.9 / 12.5-14.8 | - | Blender at 99% |
| PRO 5000, run 2 (20:06:27) | 0 | no | 10.72-11.78 | 10.73-12.54 (0.53-0.62 ms) | 11.7-13.6 / 11.8-12.6 / 11.8-16.8 | 28.36-28.81 | Blender at 100%; device-resident `sum` fell to 111-118 GB/s from 201-215 in run 1 |

Values in GB/s (10^9 bytes); measured by this check on this workstation. Commands: `export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<1|2>; timeout 110 /opt/conda/bin/python3 uva_read_bench.py '<name>'` and `... uva_read_sms.py '<name>'` in `logs/deepseek-v41-verify-rank2/` [L9].

- WSL2 does not block zero-copy reads: on the idle PRO 6000 they reach 76-88% of the 56.7 GB/s copy rate measured by the rig survey, independent of the block count from 8 to 188
- The PRO 5000 runs were disturbed by time-sharing with another process; the copy engine kept 28.4-28.8 GB/s, kernels did not. At the PRO 6000 ratio, an idle x8 link gives about 21.9-25.3 GB/s zero-copy (estimate)
- The publisher's cold kernel (trellis decode and GEMM on a 32-SM side stream in decode) reads at about 22-25 GB/s on x16 links (claimed in the patch), below the zero-copy ceiling. If that rate is set by the link, the x8 rank reads at about 11-12.5 GB/s; if it is set by the kernel, about 22 GB/s, under the x8 ceiling. The redo uses 11 GB/s (low set) and 22 GB/s (high set)
- Attribute 91 = 0 means that the host pointer is not a device pointer for registered memory; the device pointer must come from `cudaHostGetDevicePointer` [N2]. vLLM's own UVA view does this (`csrc/cuda_view.cu`) [V6]; the recipe's `_uva_alias(host)` (plugin patch, line 723) and the `THOR_EMBED_HOST` hook (`sitecustomize.py`, line 825) build the alias from `host.data_ptr()` [D9][D10]. The host-pointer alias was not run here, to avoid an illegal-address fault on cards shared with other projects

## Decode estimate, redone

Same method as 03: per-token time = time to read each tier's bytes at that tier's rate plus all-reduce and non-bandwidth time O. The low set adds GPU and cold time; the high set overlaps them (the recipe runs cold experts on a side stream). The PRO 5000 rank sets the pace. Per-rank bytes: dense 8.523/2 GB (low) or 7.861/2 GB (high), hot experts h × 3.185/2 GB, cold experts (1 − h) × 3.185/2 GB. VRAM rate 490.5 (low) and 863 GB/s (high) for the PRO 5000 [L2]. O = 12 / 3 ms [L2].

| Case | Hit share h, low / high | Low set, ms | High set, ms | Low, tok/s | High, tok/s | Central, tok/s |
|---|---|---|---|---:|---:|---:|
| 03-fit-analysis, reproduced | 0.75 / 0.85 | 11.12 + cold 14.42 (27.6 GB/s) + 12 + 12 = 49.5 | max(6.51, cold 8.29 at 28.8) + 5.92 + 3 = 17.2 | 20.2 | 58.1 | 30.0 |
| Corrected | 0.75 / 0.85 | 11.12 + cold 36.19 (11 GB/s) + 6.68 + 12 = 66.0 | max(6.12, cold 10.86 at 22) + 5.92 + 3 = 19.8 | 15.2 | 50.6 | 23.3 |
| Corrected, plan built from this host's traffic | 0.90 / 0.95 | 11.61 + 14.48 + 6.68 + 12 = 44.8 | max(6.31, 3.62) + 5.92 + 3 = 15.2 | 22.3 | 65.7 | 33.3 |
| Corrected, traffic unlike the plan | 0.55 / 0.70 | 10.47 + 65.15 + 6.68 + 12 = 94.3 | max(5.85, 21.72) + 5.92 + 3 = 30.6 | 10.6 | 32.6 | 16.0 |
| Corrected, 25.7 GiB held on the PRO 6000 | 0.70 / 0.82 | 10.96 + 43.43 + 6.68 + 12 = 73.1 | max(6.07, 13.03) + 5.92 + 3 = 21.9 | 13.7 | 45.6 | 21.0 |

Central = 2,000 / (T_low + T_high). All rows are estimates without DSpark; source `logs/deepseek-v41-verify-rank2/estimate.log` [L10].

- The cold path decides the high set in every corrected row except the matched-plan row; the read rate of the publisher's kernel on the x8 link is the largest single unknown after the hit share
- Hit-share basis: the published 30%-cold plans put 2.4-5% of agentic decode routings on cold experts when matched and 11-24% when unmatched [D6]; Zipf and lognormal usage curves calibrated to those points give 5-15% (matched) and 22-47% (unmatched) cold routings at 54% cold (estimate) [L10]. The 0.75-0.85 of entry 2 lies between those cases
- Not modelled: the PRO 5000 has 110 SMs against 188 on the PRO 6000 (measured here [L8]); the 32-SM cold stream takes 29% of its SMs against 17% on the PRO 6000, and the recipe's split-K GEMV table and MoE scheduler were tuned on 188-SM cards [D3][D4]
- Publisher reference point with DSpark: agent turns took 29.2 ms per verification step at 3.58 tokens with 2.4% cold routings (measured by diffbot) [D8]

## Delivery on this host

- **Docker** - a Docker client reaches a Docker Desktop 4.94.0 engine (29.8.2, 503.2 GiB, 64 CPUs) through `DOCKER_HOST=unix:///run/dockersock/docker.sock` [L6]. That socket is a proxy: no output after an HTTP upgrade (`docker run` prints nothing, BuildKit fails), a per-user prefix on container names, bind mounts resolved on the daemon's filesystem, and task containers on a network without internet access [L5]. `docker info` through it lists 0 containers, 0 images and no runtimes [L6]. `build.sh` uses `docker run --name` + `docker commit "$C"` and clones from GitHub inside the build container; `serve.sh` bind-mounts the pack, the recipe and `sitecustomize.py` by host path and needs `--gpus all --ipc host --network host --cap-add IPC_LOCK` [D4][D5]. Whether the proxy grants GPUs to a container was not tested
- **Native venv instead** - the pinned nightly wheel `vllm-0.31.1rc1.dev376+g5555a2d8f-cp38-abi3-manylinux_2_28_x86_64.whl` is published [V7]; the image `vllm/vllm-openai:nightly-5555a2d8...` (amd64, 9.2 GB, pushed 2026-10-13) also exists [X1]. A venv needs the six vLLM patches, `vllm-exl3` at `d3cfd394` with `exl3-thor.patch`, ExLlamaV3 at `5be88657` built for `12.0a`, the `xmoe` and `xmoe_do` kernels, the sfxnz helper commit `460ac89c`, `sitecustomize.py` on the Python path, and the fix to the two host-pointer aliases [D5][D9][D10]. This project has built vLLM venvs (0.24.0, 0.31.0) and ExLlamaV3 (E18) on this host [L4]
- **WSL2 pinned memory in vLLM** - `is_pin_memory_available()` returns `VLLM_WSL2_ENABLE_PIN_MEMORY` under WSL2 kernels at or above 4.19.121, and `is_uva_available()` follows it; the INT4 Engram tables need UVA [V1][V2][V5]
- **NCCL** - this host needs `NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0` and `/dev/shm` above its current 64 MiB (E23-H74 remounted it to 4 GiB; not persistent) [L4][L11]. `NCCL_P2P_DISABLE=1` is redundant under WSL2, where NCCL already reports P2P disabled (E24-H85), and harmless; satgeze reports an NCCL init deadlock with P2P on an asymmetric Blackwell pair under its OS [X3][L4]. The recipe disables vLLM's custom all-reduce [D4]
- **Engram layout** - vLLM shards the INT4 Engram tables across TP ranks (`engram_head_shard_rank`), so the 103.29 GiB are pinned once, about 51.6 GiB per rank [V5]

## Observed GPU state during this check

| Time | PRO 6000 (index 1) | PRO 5000 (index 2) | Source |
|---|---|---|---|
| 19:55:04 | 0 MiB, 0% | 5,922 MiB, 99% | `nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv` |
| 20:03:09-20:06:35 | 0 MiB, 0%, 14-16 W | 917-5,924 MiB, 1-100%, 118-226 W, alternating | same query before and after each benchmark |

- pid 1733356 is `/home/lab/.local/opt/blender-4.5.9-linux-x64/blender -b -P src/scenes.py -- saint`, started at about 19:37; `nvidia-smi --query-compute-apps` lists it on all three cards (`ps -o pid,etime,pcpu,rss,args -p 1733356`) [L7]
- The 26,336 MiB process seen on the PRO 6000 at 18:53 (pid 1591809) was gone at 19:55
- A TP2 server with one rank on the PRO 5000 shares that card's SMs with this render process whenever it runs; the device-resident reduction rate on the PRO 5000 fell from 201-215 to 111-118 GB/s between two of this check's runs [L9]

## Checks that would settle the open claims

1. Pinned-memory ceiling: `cudaHostRegister` in 4 GiB chunks up to 222 GiB, in two processes (the WSL2 open question 1 of 03)
2. Cold-kernel read rate on the PRO 5000: run the `xmoe` cold launch with `EXL3_HOST_OVERLAP_SMS=32` on registered memory while the card is otherwise idle
3. Hit share: serve once in eager mode with a starter plan of about 55% cold and `EXL3_EXPERT_STATS`, then build the plan with `make_plan.py` from that traffic
4. WSL2 start: native venv, both alias fixes, `VLLM_WSL2_ENABLE_PIN_MEMORY=1`, the E23 NCCL settings, `UTIL` set below the free fraction of the PRO 6000

## Sources

Web sources, all read on 2026-10-16. Hugging Face files were fetched with `curl -sL` into `logs/deepseek-v41-verify-rank2/`, at repository revision `6062be5f0f43c50ba562ef4e7087d4fc83eea36c` (last modified 2026-10-15 09:11 UTC); base URL `https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000/resolve/6062be5f0f43c50ba562ef4e7087d4fc83eea36c/`.

- D1. diffbot model card - https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000 (`diffbot-README.md`)
- D2. Hugging Face model API, file sizes - https://huggingface.co/api/models/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000?blobs=true (`diffbot-api.json`)
- D3. `recipe/README.md` - memory layout, 77 GiB weights per GPU, startup 430 s, VRAM trims, cold-routing shares
- D4. `recipe/serve/serve.sh` - defaults (`UTIL=0.92`, `KV_MEM`, `--disable-custom-all-reduce`, autotune off, Docker flags)
- D5. `recipe/docker/build.sh` - base image, pinned commits, `docker run` + `docker commit` build
- D6. `recipe/plans/README.md` - plan sizes, cold shares per plan and traffic, "routing counts ... are not included"
- D7. `recipe/plans/make_plan.py` - plan builder, any cold percentage, eager-mode statistics
- D8. `recipe/results/RESULTS.md` - KL configuration, speeds, peak memory, startup 441-480 s, host CPU and RAM
- D9. `recipe/patches/vllm-exl3/exl3-thor.patch` - `cudaHostRegister(..., 3)`, `_uva_alias(host.data_ptr())` (line 723), "SM loads (~22-25 GB/s)" (lines 8-12), `EXL3_HOST_COLD_PACK` default 2 bits (lines 651-657), eager-only statistics (lines 595-598)
- D10. `recipe/patches/vllm/sitecustomize.py` - `THOR_EMBED_HOST` alias from `host.data_ptr()` (lines 817-825)
- V1. vLLM `vllm/platforms/cuda.py` at `5555a2d8` - WSL2 pin gate (lines 302-321), WDDM warning (lines 346-364) - https://raw.githubusercontent.com/vllm-project/vllm/5555a2d8f7116b2b4877f66516f4128176cf722a/vllm/platforms/cuda.py
- V2. vLLM `vllm/envs.py` and `vllm/utils/platform_utils.py` at `5555a2d8` - `VLLM_WSL2_ENABLE_PIN_MEMORY`, `is_uva_available` - same base path
- V3. vLLM `vllm/v1/worker/utils.py` (`request_memory`, lines 716-772) and `vllm/v1/worker/gpu_worker.py` at `5555a2d8` - same base path
- V4. vLLM `vllm/models/deepseek_v41/nvidia/model.py` at `5555a2d8` - decoder layer reductions (lines 520-660) - same base path
- V5. vLLM `vllm/models/deepseek_v41/common/engram.py` at `5555a2d8` - Engram head shards per TP rank, UVA requirement - same base path
- V6. vLLM `csrc/cuda_view.cu` at `5555a2d8` - `cudaHostGetDevicePointer` in vLLM's UVA view - same base path
- V7. vLLM wheel index for `5555a2d8` - https://wheels.vllm.ai/5555a2d8f7116b2b4877f66516f4128176cf722a/vllm/
- V8. vLLM issue #56892, comments of 2026-10-02 (xzwgit, autotune over 50 min) and 2026-10-11 (Lei-010, 1M startup 1,002 s) - https://github.com/vllm-project/vllm/issues/56892 (read through `https://api.github.com/repos/vllm-project/vllm/issues/56892/comments`)
- N1. NVIDIA CUDA on WSL user guide, known limitations - https://docs.nvidia.com/cuda/wsl-user-guide/index.html
- N2. CUDA Runtime API, memory management (`cudaHostRegister`, `cudaHostGetDevicePointer`, `cudaDevAttrCanUseHostPointerForRegisteredMem`) - https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html
- X1. Docker Hub tag `vllm/vllm-openai:nightly-5555a2d8f7116b2b4877f66516f4128176cf722a` - https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags/nightly-5555a2d8f7116b2b4877f66516f4128176cf722a
- X2. AtomicChat KL protocol and reference logprobs - https://huggingface.co/datasets/AtomicChat/DeepSeek-V4.1-Flash-NVFP4-metrics
- X3. satgeze EXL3 2.0 bpw card, NCCL P2P deadlock note (lines 27, 149-152) - https://huggingface.co/satgeze/DeepSeek-v4.1-Flash-EXL3-2.0bpw-Ablit-EngramQ4-SM120-Dual-RTX-Pro-6000 (cited for the NCCL note only; 2-bit pack excluded)

Local sources (paths relative to `/home/lab/workspace/learning/projects/gpu-benchmark`):

- L1. `reports/research/deepseek-v41/01-rig-survey.md` - copy rates, pinned evidence (46.84 GiB), disk 3.3-4.2 GB/s, `/dev/shm`, host RAM
- L2. `reports/research/deepseek-v41/03-fit-analysis.md` - entry 2, rank size 61.6 GiB, bytes per token, VRAM rates, O
- L3. `reports/research/deepseek-v41/02-checkpoints-quality.md` - EXL3 3.0 bpw experts 189.84 GiB, KL table
- L4. `docs/experiments/quantized-inference-experiments.md` - E23-H74 (`sed -n 1334,1347p`), E23-H75 (`sed -n 1350,1366p`), E24-H85 (`sed -n 1502,1516p`)
- L5. `docs/experiments/e30-agentic-codegen-benchmark-spec.md` lines 57-62 - Docker socket proxy behaviour (`sed -n 50,75p`)
- L6. `docker version`, `docker info`, `ls -la /run/dockersock/`, `echo $DOCKER_HOST` (read-only, 19:55)
- L7. `nvidia-smi --query-gpu=...`, `nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv`, `ps -o pid,etime,pcpu,rss,args -p 1733356` (19:55-20:06)
- L8. `logs/deepseek-v41-verify-rank2/sm-count.log` - `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 /opt/conda/bin/python3 -c "...get_device_properties..."`: 188 and 110 SMs
- L9. `logs/deepseek-v41-verify-rank2/uva-read-pro6000.log`, `uva-read-pro5000.log`, `uva-read-pro5000-repeat.log`, `uva-read-sms-gpu1.log`, `uva-read-sms-gpu2.log` - scripts `uva_read_bench.py` and `uva_read_sms.py` in the same folder
- L10. `logs/deepseek-v41-verify-rank2/estimate.log` (`/opt/conda/bin/python3 -I est.py`) and `cold-share-model.log` (`/opt/conda/bin/python3 -I lorenz.py`); scripts in the same folder
- L11. `df -h /dev/shm` - 64 MiB (19:55)
<!-- complete -->
