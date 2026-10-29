# GLM-5.3-Flash - check of shortlist entry 2 (ExLlamaV3 + EXL3 3.05 bpw)

Adversarial check of shortlist entry 2 of `03-fit-analysis.md`, dated 2026-10-16: ExLlamaV3 1.5.x / 1.6.2 served by TabbyAPI, checkpoint `turboderp/GLM-5.3-Flash-exl3` branch `3.05bpw`, layer split over the RTX PRO 6000 Max-Q (nvidia-smi index 1) and the RTX PRO 5000 72GB (index 2). No engine was installed or started and no weights were downloaded. New local work: the safetensors headers of the `3.05bpw`, `2.05bpw` and `sc_3.10bpw` branches read by HTTP range request, a read of the ExLlamaV3 v1.6.2 and TabbyAPI `main` sources, and one short cross-card copy probe on the PRO 6000 and PRO 5000 (64 MiB at most, no model).

Number labels: **measured** (by whom, on which hardware), **claimed** (stated by a source without a published method), **estimate** (derived here; arithmetic in `logs/glm-53-flash-verify-rank2/recompute.log`). Every web source was read on 2026-10-16. Paths are relative to `/home/lab/workspace/learning/projects/gpu-benchmark`. GB = 10^9 bytes, GiB = 2^30 bytes.

## Summary

Verdict: **weakened**. The speed estimate survives and rises slightly when both the reference run and the target are counted from header bytes, but two of its six claims are refuted (bytes per token; an Anthropic endpoint in TabbyAPI), the other four are unconfirmed at least in part, and two of its blockers are obsolete.

- Bytes per token are 9.016 GB, not 6.887 GB (+31%), read from the headers of the 15 shards. The pack is not "all linears at 3.05 bpw": routed experts are stored at 3 bits, attention and shared-expert projections at 5 bits, the dense MLP at 4 bits, the head at 6 bits, and the KDA low-rank projections, the MLA `kv_b_proj` and the router stay in FP16
- The same header read raises the 2.05 bpw reference to 6.973 GB per token, so its efficiency is e = 0.364, not 0.256. With both corrections the pair estimate is 67.1 tok/s (63.1-71.7) against 64.1 (58.0-71.7) in step 03 (estimate). The rig-survey tier method of the DeepSeek study gives 50.1 (35.9-82.9) against 58.7 in step 03 (estimate)
- TabbyAPI `main` serves no Anthropic Messages endpoint: its routers expose `/v1/completions`, `/v1/chat/completions`, `/v1/embeddings` and Kobold routes only. Claude Code needs a translation proxy, which is not checked
- Obsolete blockers: ExLlamaV3 1.6.2 has no flash-attn dependency (attention, cache and recurrent kernels are Triton or its own extension), and it drafts with GLM's MTP head (`Glm5NextMTPModel`; TabbyAPI `draft_mode: mtp`); the branch ships `mtp.safetensors` (2.86 GB). The MTP gain is not measured
- Measured on this host (2026-10-16 23:25): torch reports no peer access between the PRO 6000 and the PRO 5000 in either direction, direct cross-card copies of 256 B to 64 MiB return correct data, and a 32-64 KiB hidden-state hand-off costs 0.15-0.19 ms direct or 0.08-0.10 ms bounced through host memory (median). The false-P2P condition of issue #333 (peer access reported, copies returning zeros) does not occur on this pair with torch 2.14.1, and v1.6.2 already contains the copy probe that guards against it
- Unconfirmed, counted against the entry: an install on the host's torch 2.14.1 (no wheel exists; TabbyAPI pins torch 2.11.0), any GLM run on ExLlamaV3 under WSL2 or any WSL2 layer split, the decode time on the 300 W Max-Q, the KL of the 3.05 pack on the registry panel (estimate 0.043-0.050), and a working Anthropic proxy
- If the rank-1 check leaves Maya at 59.4 tok/s, the corrected central estimate of entry 2 is 13% above it, outside the 10% band in which step 03 let feasibility decide the order. The missing native `/v1/messages` endpoint and the absence of any WSL2 GLM run remain the feasibility case against entry 2

## Claims

| # | Claim of the entry | Verdict | Finding | Source |
|---|---|---|---|---|
| 1 | ExLlamaV3 1.5.x/1.6.2 installs on torch 2.14.1 + CUDA 13 under WSL2 and runs GLM without a flash-attn build | Partly confirmed; install and run unconfirmed | No flash-attn dependency in v1.6.2 (confirmed). No wheel for torch 2.14: the 1.6.2 wheels cover cu128 with torch 2.8-2.11 and cu132 with torch 2.11-2.13, cp310-cp314; the py3-none-any wheel JIT-compiles at first import. TabbyAPI's cu13 extra pins torch 2.11.0+cu130 with `exllamav3-1.6.2+cu132.torch2.11.0` (cp314 Linux included), so a new venv with prebuilt wheels exists. Not run here | W4, W5, W9 |
| 2 | The 3.05 bpw shards read about 6.9 GB per decoded token (header read) | Refuted | 9.016 GB per token: 3.183 routed + 5.833 non-expert (header read) | L-H1, table below |
| 3 | Decode time at 3.05 bpw on the Max-Q lies between bandwidth scaling (e 0.256) and the 2.05 bpw time | Unconfirmed | Not measurable without an install. With header bytes the low bound is e 0.364, not 0.256; the bounds are 63.1 and 71.7 tok/s on the pair. The edition and power limit of turboderp's "Pro 6000" are still not stated | W4, recompute.log |
| 4 | Autosplit across a 96 GB and a 72 GB card without P2P returns correct tensors (issue #333, `EXLLAMA_NO_P2P_COPY=1`) | Precondition confirmed; end-to-end unconfirmed | Measured here: no peer access reported, direct copies correct. v1.6.2 `util/device_copy.py` probes each device pair at the first move and bounces through host memory when a copy is wrong. #333 is still open on GitHub; its fix is in the v1.6.2 release. No GLM layer split ran here | M1, W5, W6 |
| 5 | KL of the 3.05 bpw pack on the registry panel lies near the 3-bpw class (0.0505) | Unconfirmed | No registry row for `3.05bpw` (registry revision 394b6475, unchanged since 2026-09-10). turboderp's own trace: 3.05 bpw 0.0681, sc_3.10 0.0574, 4.05 0.0346, 2.05 0.1929. Scaled by the registry-to-turboderp ratio of the 2.05 and 4.05 branches (0.630-0.737), 3.05 bpw would score 0.043-0.050 on the registry panel (estimate) | W3, W10 |
| 6 | TabbyAPI or a proxy serves the Anthropic Messages API for Claude Code | Refuted for TabbyAPI; proxy unconfirmed | No `/v1/messages` route in TabbyAPI `main` (commit 63860e69, 2026-10-16). r12 relies on a native endpoint ("Strata and vLLM 0.31.0 both serve it by default, so no proxy is needed") | W9, L4 |

## Bytes per decoded token, read from the EXL3 headers

Method: for each `.safetensors` file of a branch, the first 8 bytes give the header length, and a second range request reads the JSON header; tensor bytes are `data_offsets[1] − data_offsets[0]`. No tensor data was read. Routed bytes per token = 8/288 of the routed-expert bytes of the 42 MoE layers; non-expert = attention (KDA, MLA, DSA indexer), dense MLP, shared expert, router, mHC, norms and output head; the embedding row, the MTP layer (layer 45) and the vision tower are left out, as in step 03. Bits per tensor class come from the trellis shape `[rows/16, cols/16, 16 × K]`, K = bits.

| Group | 3.05bpw (GB) | Storage in 3.05bpw | 2.05bpw (GB) | sc_3.10bpw (GB) |
|---|---:|---|---:|---:|
| Routed experts, 42 layers (total) | 114.598 | 3 bits (3.01 bpw with scales) | 76.548 | 115.504 (one layer at 4 bits) |
| KDA attention, 34 layers | 3.095 | `qkv_proj`, `o_proj` 5 bits; `f/g/b` low-rank projections FP16 (0.232) | 2.524 | 3.665 |
| MLA attention, 12 layers | 1.062 | `q_a/q_b/kv_a/o_proj` 5 bits; `kv_b_proj` FP16 (0.369) | 0.924 | 1.201 |
| Shared expert, 42 layers | 0.662 | 5 bits | 0.530 | 0.794 |
| Output head | 0.476 | 6 bits | 0.397 | 0.476 |
| Dense MLP, 3 layers | 0.227 | 4 bits | 0.170 | 0.340 |
| mHC, router, DSA indexer, norms | 0.311 | FP32, FP16, 5-bit `wq_b` | 0.302 | 0.320 |
| **Routed per token** | **3.183** | | 2.126 | 3.208 |
| **Non-expert per token** | **5.833** | | 4.847 | 6.796 |
| **Total per token** | **9.016** | | **6.973** | 10.004 |
| Step-03 estimate of the total | 6.887 | "every linear at 3.05" | 4.895 | - |
| Text model resident (no vision, no MTP) | 113.34 GiB | | 76.99 GiB | 115.08 GiB |
| MTP layer / vision tower | 2.67 / 0.56 GiB | MTP experts 3 bits, vision 6 bits | 1.80 / 0.49 GiB | 3.50 / 0.56 GiB |

- Commands: `logs/glm-53-flash-verify-rank2/scripts/fetch_headers.sh logs/glm-53-flash-verify-rank2/exl3-headers` (3.05bpw; same range requests in a shell loop for the other two branches, `fetch-headers-2.05bpw.log`); `python3 -I logs/glm-53-flash-verify-rank2/scripts/exl3_bytes.py <headers dir>` (`exl3-bytes.log`, `exl3-bytes-2.05bpw.log`, `exl3-bytes-sc3.10.log`); `python3 -I logs/glm-53-flash-verify-rank2/scripts/exl3_bits.py <headers dir>` (`exl3-bits.log`)
- The 2.05bpw branch follows the same pattern one step lower: experts 2 bits, attention and shared expert 4 bits, dense MLP 3, head 5. Both branches were converted with exllamav3 1.4.4 (`quantization_config.version` in `config.json`)
- The `3.05bpw` branch is unchanged since its upload of 2026-08-28 (`332ab457`, the only weight commit; tree identical to the step-02 read)
- The non-expert bytes are 59% above the step-03 estimate; the routed bytes are 1.3% below it. The step-03 size check (124.2-124.9 GB predicted against 125.3 GB listed) passed because the extra attention bytes are small against 114.6 GB of experts

## Decode estimates, recomputed

Conventions of step 03 kept: usable VRAM by the 90% rule (PRO 6000 82.0 GiB, PRO 5000 57.6 GiB), bytes split between the cards in the ratio of usable GiB unless stated, 0.15 ms hand-off, high set = 2.05 bpw time per token (10.68 ms, measured by turboderp) held constant and scaled by SM count (188 against 110, measured here, `sm-count.log`), central = 2,000 / (T_low + T_high). Command: `python3 -I logs/glm-53-flash-verify-rank2/scripts/recompute.py` (`recompute.log`). Every value is an estimate.

| Case | Step 03 | Low | High | Central | Arithmetic of the low value |
|---|---|---:|---:|---:|---|
| Pair, split 0.587 / 0.413 | 64.1 (58.0-71.7) | 63.1 | 71.7 | **67.1** | 9.016 GB → 5.723 ms at published bandwidth; ÷ 0.364 = 15.70 + 0.15 = 15.85 ms |
| Pair, `gpu_split` [82.0, 31.3] (PRO 6000 at the 90% rule) | - | 65.7 | 77.4 | 71.0 | split 0.723: 5.495 ms ÷ 0.364 + 0.15 = 15.23 ms |
| Pair, default autosplit, about 88 GiB on the PRO 6000 | - | 66.7 | 79.9 | 72.7 | split 0.776: 5.406 ms ÷ 0.364 + 0.15 = 14.98 ms |
| Pair, 25.72 GiB held on the PRO 6000 | 57.8 (52.2-64.8) | 61.4 | 68.2 | 64.6 | 113.34 GiB fits 113.9 GiB usable, split 0.494: 5.879 ms ÷ 0.364 + 0.15 = 16.28 ms |
| Pair, PRO 6000 share at 0.82x (Max-Q thermal slowdown, DEF-ENV-12) | not quantified | 56.7 | 65.2 | 60.6 | |
| Pair, rig-survey tiers (654 / 1,150 GB/s on the PRO 6000, × 0.75 on the PRO 5000, + 12 / 3 ms) | 58.7 (41.4-100.4) | 35.9 | 82.9 | 50.1 | 9.016 GB at 654 / 490.5 GB/s = 15.68 + 12 + 0.15 = 27.83 ms |
| Pair, `sc_3.10bpw` (KL 0.0574 on turboderp's trace) | - | 56.9 | 71.7 | 63.4 | 10.004 GB → 6.350 ms ÷ 0.364 + 0.15 = 17.58 ms |
| Ceiling, dense-model effective bandwidth (1,155 / 866.5 GB/s, rig survey) | - | | | 112.6 | 8.88 ms |
| Ceiling, published bandwidth | - | | | 174.7 | 5.72 ms |

- The central value rises although the bytes rose, because the reference run was under-counted by more (6.973 against 4.895 GB, +42%) than the target (9.016 against 6.887 GB, +31%). Applying the step-03 factor 0.256 to the true 9.016 GB would give 44.4 tok/s for the low value; that mixes a header-read target with a bit-rate reference and is not used
- e = 0.364 for the 2.05 bpw run equals the low factor of the other GPU engines in step 03 (0.365-0.366, gpt-oss-120b in llama.cpp and Qwen3.8 in vLLM without MTP). The special ExLlamaV3 factor 0.256 of step 03 was an artefact of the bit-rate estimate
- Both bounds still rest on one run elsewhere: GLM 2.05 bpw, 93.65 tok/s decode at S=1 after a 4K prefill on a "Pro 6000" of unstated edition, ExLlamaV3 1.5.0, no drafting listed for that row (W4). No GLM decode on ExLlamaV3 exists on a Max-Q, under WSL2, or across two cards
- The default autosplit fills the first CUDA device before it moves to the next (`model_ls.py`, `current_device_i` advances when a module does not fit the budget). With `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2` the PRO 6000 is filled first, which is faster than the proportional split assumed in step 03 and leaves less on the display card; the 88 GiB row assumes about 7 GiB of cache and buffers on the PRO 6000 (estimate)
- MTP drafting is available but not counted; GLM's measured acceptance elsewhere is 2.23-2.31 tokens per step (step 03). Its weights add 2.67 GiB

### PRO 6000 alone

| Item | Step 03 | Corrected (estimate) | Basis |
|---|---|---|---|
| Experts in VRAM | 67.9% | 71.8% | 82.0 GiB usable − 5.43 GiB non-expert = 76.6 of 106.73 GiB; the BF16 embedding (1.18 GiB) stays in host RAM (`modules/embedding.py`: `"prefer_cpu": not quantized`) |
| Experts on the CPU | 34.7 GiB | 30.1 GiB | |
| Bytes per token | - | 8.117 GB GPU + 0.899 GB CPU | header bytes |
| Decode | 36.7 (29.9-47.7) | 39.3 (32.9-48.9) | low: GPU at e 0.364 + CPU 50 GB/s (E24-H83 here); high: CPU 112 GB/s |

- The high CPU rate is back-solved from turboderp's measured 30.61 tok/s for GLM 3.05 bpw on an RTX 5090 + Threadripper 7960X with 80% CPU offload (W4): 6.469 GB on the GPU at e 0.364 take 9.91 ms, leaving 22.76 ms for 2.547 GB of CPU experts = 112 GB/s (estimate; assumes 80% means 80% of the routed experts). This host measured 136-150 GB/s host-RAM read with 32 threads (rig survey)
- The pinned arena uses `memfd_create` on Linux, not `/dev/shm`; 30.1 GiB is below the 46.84 GiB proven pinned here. The CPU-MoE hand-off segment is a POSIX shared-memory segment, and `moe_cpu_host.py` checks it against `/dev/shm`, which is 64 MiB in this container; its size was not computed. This applies only to placements with CPU experts
- `cpu_moe_split_experts` (TabbyAPI option; coldest experts on the CPU, hot experts promoted into spare VRAM, overlapped with GPU compute) is an alternative to whole-layer offload; its gain is not measured and not counted

## Placement corrections

| Item | Step 03 | Corrected | Source |
|---|---|---|---|
| Weights to place | 116.7 GiB (branch total) | 113.34 GiB text model; + 0.56 GiB with `vision: true` (TabbyAPI default `false`); + 2.67 GiB with `draft_mode: mtp` | header read; TabbyAPI `config_sample.yml` line 265 |
| Split | 68.5 / 48.2 GiB, proportional | Default autosplit fills the PRO 6000 first; `gpu_split` sets the split in GB per device | `exllamav3/model/model_ls.py`; `config_sample.yml` lines 136-160 |
| Spare under the 90% rule | about 23 GiB | 26.3 GiB text only; 25.8 with vision; 23.1 with vision and MTP | 139.7 − weights |
| 25.72 GiB held on the PRO 6000 | 2.8 GiB of experts to the CPU | Text model fits with 0.59 GiB left; vision (0.56 GiB) uses that margin; MTP moves 2.1 GiB of experts to the CPU | 113.9 GiB usable |
| Cache at 256K tokens | about 4-6 GiB | 5.3-6.9 GiB (estimate): 82.3 GiB (k6v6) and 83.9 GiB (FP16) total measured by turboderp at 2.05 bpw, v1.4.8, one GPU, minus 76.99 GiB text resident; v1.6.2 states "Less VRAM overhead for GDN/KDA/MLA layers" | W7, W4 |
| Checkpoint copy | 125.3 GB | 125.26 GB branch; 121.70 GB of text-model tensors; `mtp.safetensors` (2.86 GB) can be skipped without MTP | branch tree |
| Load time | 30-38 s at 3.3-4.2 GB/s | 29-37 s for 121.7 GB (estimate) | rig survey |

## Blocker corrections

| Blocker in the entry | Status | Finding | Source |
|---|---|---|---|
| Efficiency rests on one 2.05 bpw run on an RTX PRO 6000 of unstated edition | Holds | Edition still not stated; no other GLM decode figure on a resident ExLlamaV3 layout found | W4; web search W11 |
| Bytes per token not read from the EXL3 headers | Resolved | 9.016 GB per token | L-H1 |
| No WSL2 report | Outdated | WSL2 reports exist, none with GLM or a layer split: #307 (RTX 5060 Ti sm_120, WSL2, v1.4.3, crash closed as the reporter's own wrapper error, "It works now"); #258 (WSL, v1.2.1 works); #50 (WSL Ubuntu, RTX 4090, TabbyAPI, VRAM split error at large context, closed). #245 is open: tensor parallel over 2x RTX 5070 under WSL2 crashes in `pg_gather_kernel` with non-greedy sampling; it concerns TP, not the layer split of this entry | W8 |
| exllamav3 0.0.43 had no flash-attn wheel (E18-H54) | Obsolete | v1.6.2 `requirements.txt` and `pyproject.toml` list no flash-attn; no `flash_attn` import in the package; README: "the attention, cache and recurrent kernels are Triton" | W5 |
| Quality at 3.05 bpw with attention quantized not measured | Narrowed | Attention is at 5 bits, not 3.05. turboderp's trace: 0.0681 (3.05) against 0.0574 (sc_3.10) and 0.0346 (4.05); registry row still missing | W3, L-H1 |
| No MTP draft | Refuted | `architecture/glm5_next_mtp.py` (`Glm5NextMTPModel`), generator `mtp_draft` path; TabbyAPI `draft_mode: mtp` loads the `mtp` component (`backends/exllamav3/model.py` lines 390-427) | W5, W9 |
| Anthropic Messages API in TabbyAPI not checked | Checked: absent | No `/v1/messages` route; a proxy is required | W9 |

## Measurements on this host

M1 - cross-card copy probe, 2026-10-16 23:25 CEST, `export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2; timeout 110 /opt/conda/bin/python3 -P logs/glm-53-flash-verify-rank2/scripts/p2p_probe.py` with torch 2.14.1+cu130 (log `logs/glm-53-flash-verify-rank2/p2p-probe.log`). Before the run the PRO 6000 held 548 MiB and the PRO 5000 1,187 MiB (`nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv`); no other project's process was stopped.

| Measurement | Result |
|---|---|
| `torch.cuda.can_device_access_peer` PRO 6000 → PRO 5000 / PRO 5000 → PRO 6000 | False / False |
| Direct `.to()` copy and copy back, 256 B, 64 KiB, 4 MiB, 64 MiB | Equal to the source in both directions, all sizes |
| Hand-off 1 × 4 × 4096 bf16 (32 KiB), direct `.to()` + sync | median 191.4 µs, p90 231.0 µs |
| Same, bounced through host memory (`EXLLAMA_NO_P2P_COPY=1` path) | median 78.2 µs, p90 97.9 µs |
| Hand-off 1 × 4 × 4096 fp32 (64 KiB), direct | median 151.2 µs, p90 178.9 µs |
| Same, bounced | median 95.6 µs, p90 123.5 µs |

- The step-03 charge of 0.15 ms per token lies inside the measured 0.08-0.19 ms for one card boundary; ExLlamaV3's probe would choose the direct path here (copies correct), and `EXLLAMA_NO_P2P_COPY=1` would choose the faster bounce, a difference under 1% of a 15 ms token
- SM count: `torch.cuda.get_device_properties(i).multi_processor_count` → PRO 6000 188, PRO 5000 110, both cc 12.0 (`sm-count.log`)

## Next checks that would decide the entry

1. Install in a new venv from TabbyAPI's cu13 extra (torch 2.11.0+cu130, `exllamav3-1.6.2+cu132.torch2.11.0-cp314`), which avoids the torch 2.14.1 question; check: `import exllamav3` and a Triton kernel compile on sm_120 under WSL2
2. One decode run on the pair after the Star Colonel confirms the PRO 5000 for GLM: `gpu_split` [82, 32], `vision: false`, with and without `draft_mode: mtp`; check: tok/s at 4K and 64K context against 63.1-71.7
3. A translation proxy from `/v1/messages` to `/v1/chat/completions`, tested with the r12 launcher; until then entry 2 cannot serve Claude Code
4. KL of `3.05bpw` and `sc_3.10bpw` on the registry panel, or adoption of `sc_3.10bpw` (1.74 GiB more, 16% lower KL on turboderp's trace, 63.4 instead of 67.1 tok/s central)

## Sources

Web sources, all read on 2026-10-16:

- W1. turboderp EXL3 card and branches - https://huggingface.co/turboderp/GLM-5.3-Flash-exl3 (README of `main`: "Requires ExLlamaV3 v1.4.5 (or `dev` branch)"); `https://huggingface.co/api/models/turboderp/GLM-5.3-Flash-exl3/refs`, `.../tree/3.05bpw?recursive=true`, `.../tree/2.05bpw?recursive=true`, `.../commits/3.05bpw`; `config.json` of `3.05bpw` and `2.05bpw` (`quantization_config`: exl3 1.4.4, bits 3.05 / 2.05, head_bits 6 / 5)
- W2. EXL3 safetensors headers by HTTP range request - `https://huggingface.co/turboderp/GLM-5.3-Flash-exl3/resolve/<branch>/<file>` for `3.05bpw` (15 shards, `mtp.safetensors`, `kpool_aux.safetensors`), `2.05bpw` (12 shards), `sc_3.10bpw` (22 shards)
- W3. turboderp KL chart "GLM 5.3 Flash, self-generated in-domain trace, 28,154 input + 45,470 output tokens", noise floor 0.01378 - https://cdn-uploads.huggingface.co/production/uploads/6383dc174c48969dcf1b4fce/HRgKsFdylqpZSkBn8G5_M.png (linked from W1)
- W4. ExLlamaV3 releases (v1.5.0 2026-09-13 benchmark table: GLM5.3-Flash 2.05 bpw Pro 6000 decode 90.18 → 93.65 t/s; 3.05 bpw 5090 (gen5 x8) + TR 7960X 80% CPU offload 30.61 t/s; 3.05 bpw 5090 + AVX2 8 cores 10.30 t/s; v1.5.1 TP for GLM5.3 and pinned-arena fix; v1.6.2 2026-10-14) - https://github.com/turboderp-org/exllamav3/releases; v1.6.2 wheel list - https://github.com/turboderp-org/exllamav3/releases/expanded_assets/v1.6.2
- W5. ExLlamaV3 v1.6.2 source - https://github.com/turboderp-org/exllamav3/archive/refs/tags/v1.6.2.tar.gz (`requirements.txt`, `pyproject.toml`, `README.md` lines 25-101, `exllamav3/util/device_copy.py`, `exllamav3/model/model.py` lines 459-700, `exllamav3/model/model_ls.py` lines 140-230, `exllamav3/architecture/glm5_next.py`, `glm5_next_mtp.py`, `exllamav3/modules/mla_attn.py`, `exllamav3/modules/embedding.py` line 101, `exllamav3/util/shm.py`, `exllamav3/model/moe_cpu_host.py` lines 440-500 and 1144-1148); `master` head `058b8630` (2026-10-14, after v1.6.2) - https://github.com/turboderp-org/exllamav3/commits/master.atom
- W6. Issue #333 "Two-GPU layer split decodes gibberish on a 2× RTX PRO 6000 (sm_120) box", open; 2x RTX PRO 6000 Max-Q, Linux, driver 580.159.03, torch 2.13.0+cu130 - https://github.com/turboderp-org/exllamav3/issues/333
- W7. Issue #348 (maintainer VRAM figures at 2.05 bpw, 256K) - https://github.com/turboderp-org/exllamav3/issues/348
- W8. WSL issues - https://github.com/turboderp-org/exllamav3/issues/307, https://github.com/turboderp-org/exllamav3/issues/245, https://github.com/turboderp-org/exllamav3/issues/258, https://github.com/turboderp-org/exllamav3/issues/50, found with https://github.com/turboderp-org/exllamav3/issues?q=is%3Aissue%20WSL
- W9. TabbyAPI `main` at `63860e69` (2026-10-16) - https://github.com/theroyallab/tabbyAPI/archive/refs/heads/main.tar.gz (`endpoints/OAI/router.py`, `endpoints/core/router.py`, `config_sample.yml`, `pyproject.toml` lines 64-111, `backends/exllamav3/model.py` lines 390-427); commit id from https://github.com/theroyallab/tabbyAPI/commits/main.atom
- W10. Quant fidelity registry, revision `394b6475`, last modified 2026-09-10 - https://huggingface.co/api/datasets/malaiwah/quant-fidelity-registry; rows read from the step-02 copy `logs/glm-53-flash-hfapi/registry/measurements.jsonl`: turboderp 2.05bpw 0.1216, 4.05bpw 0.0255, no 3.05bpw row
- W11. Web searches with no relevant result: "exllamav3 WSL2 GLM-5.3-Flash", "tabbyAPI anthropic messages API /v1/messages claude code", "turboderp "Pro 6000" exllamav3 Workstation Edition OR Max-Q benchmark"

Local sources:

- L1. `reports/research/deepseek-v41/01-rig-survey.md` - VRAM totals, published bandwidth, effective VRAM tiers, host-RAM read, disk rate, `/dev/shm` 64 MiB, 46.84 GiB pinned
- L2. `reports/research/glm-53-flash/03-fit-analysis.md` and `logs/glm-53-flash-fit/fit_estimate.py` - the entry, its conventions (`usable()`, `split_ms()`, SM scaling, 0.15 ms hand-off)
- L3. `docs/experiments/quantized-inference-experiments.md` lines 1019-1032 (E18-H54, exllamav3 0.0.43 without flash-attn)
- L4. `docs/recipes/r12-claude-code-local-model.md` line 5 (Claude Code needs `POST /v1/messages`)
- L-H1. Header reads and arithmetic of this check, all in `logs/glm-53-flash-verify-rank2/`: `fetch-headers.log`, `fetch-headers-2.05bpw.log`, `exl3-bytes.log`, `exl3-bytes-2.05bpw.log`, `exl3-bytes-sc3.10.log`, `exl3-bits.log`, `recompute.log`, `p2p-probe.log`, `sm-count.log`; scripts in `logs/glm-53-flash-verify-rank2/scripts/`
<!-- complete -->
