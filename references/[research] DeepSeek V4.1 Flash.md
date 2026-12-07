# DeepSeek V4.1 Flash

Revised 2026-12-03 against the refresh reports in `reports/research/deepseek-v41/refresh-2026-12-03/` [61] and the campaign reports `05-saturation-2026-12-03.md`, `08-thread-sweep-2026-12-03.md` and `09-ista225-2026-12-03.md` [62]; the 2026-09-15 note predates the campaign, and its engine status is superseded. Revised again 2026-12-05: the sections Working-comfort ranking and Publisher quality per build add the Star Colonel's ranking criterion, the measured ranking from the campaign records [64]-[66] and the ISTA-DASLab model card [67]; where the opening paragraph and Placements name llama.cpp on the 2.25 bpw set as the runnable one-card path (2026-12-03), the ranking of 2026-12-05 is the later reading. Revised again 2026-12-06 against the maximum-performance report `25-maxperf-2026-12-06.md` [68], the context report `26-context-2026-12-06.md` [69], the fixed-set quality report `27-quality-2026-12-06.md` [70] and the Qwen comparison `28-qwen-2026-12-06.md` [71]: the sections Campaign measurements, Decode numbers, Fit on this workstation and Working-comfort ranking carry the 2026-12-06 winners, and the 2026-12-06 ranking is the later reading where it differs from 2026-12-05. Every web source below was read on 2026-12-03 except [67], read on 2026-12-05; reports [68]-[71] are local, read 2026-12-06. Labels: **(measured)** run by the named party on the named hardware, **(claimed)** stated without a published method, **(estimate)** arithmetic shown in the named report.

DeepSeek V4.1 Flash is a multimodal MoE model with 552B backbone parameters plus 196B Engram lookup parameters (claimed), MIT license, published on Hugging Face 2026-09-10. The checkpoint of record is the retrained 1017 release of 2026-10-17: 510.31 GB (475.25 GiB) in 48 shards (measured), MXFP4 routed experts and FP8 Engram (claimed). It is more than three times the 159.6 GB V4 Flash checkpoint (measured), so it does not fit the 192 GB nominal VRAM of this workstation and needs host RAM for the routed experts. Two one-card paths were known on 2026-12-03 (WSL2; one 96 GB sm_120 card; 503.2 GiB host RAM, measured): FreeToken with the official checkpoint, which keeps the official weights and has the highest estimate but no measured decode rate on this card; and llama.cpp, the runnable engine on 2026-12-03, measured with the ISTA-DASLab IQ2_XS 2.25 bpw set at 26.8 tok/s single stream maximum (23.1 mean) at default threads, 30.51 tok/s maximum at `-t 16`, and 109.8 tok/s aggregate at 32 concurrent requests measured at the default 32 threads (the sweep was not repeated at `-t 16`). The earlier Unsloth UD-Q4_K_XL run measured 16.2 tok/s single stream and 54.7 tok/s aggregate; its files were deleted on 2026-12-03. Revised 2026-12-06: NInfer on the WaveCut artifacts is the measured one-card path - the Coder IQ2_XXS build at 114.05 tok/s single-stream mean at 512 tokens (K1) and the IQ1_M repack at 85.50 (T12) - and the llama.cpp readings above remain the record of that engine on this set [68].

## Model facts

| Property | Value | Label | Source |
|---|---|---|---|
| Repository | `deepseek-ai/DeepSeek-V4.1-Flash-1017`, created 2026-10-17 02:40 UTC; weights at revision `1bae0e10` (2026-10-17 05:46 UTC); main `08c8657f` (2026-11-10) adds only `chat_template.jinja`. The 09-10 repo `deepseek-ai/DeepSeek-V4.1-Flash` is the same size and architecture. | measured (HF API) | [1], [2], [7], [8] |
| License | MIT | claimed (model card) | [1], [7] |
| Parameters | 552B backbone; Engram 196B, accessed by token lookup | claimed | [1] |
| Active parameters | 8B per token in prefill, 16B per token in decode | claimed | [1] |
| Architecture | Causal Encoder-Decoder: 40 layers, 20-layer causal encoder then 20-layer decoder; the decoder's global KV is projected from the final encoder hidden states | claimed | [1], [3] |
| Experts | 384 routed + 1 shared per MoE layer, 6 routed per token, `moe_intermediate_size` 2304, hidden size 5120 | claimed | [1], [3] |
| Attention | CSA2 (Compressed Sparse Attention 2) with Full, Reindex and Reuse modes per layer; hierarchical sparse indexer in the decoder; `index_topk` 512, sliding window 128 | claimed | [1], [3] |
| KV cache | FP4 E2M1 main KV with one E4M3 scale per 16 channels; 890 bytes per token | claimed | [1] |
| Context | 1,048,576 tokens (YaRN factor 16 over 65,536) | claimed | [1], [3] |
| Speculative decoding | 3 next-token prediction layers plus a DSpark drafter (block size 5, 128 draft experts, 3 per token) | claimed | [1], [3] |
| Vision | 32-layer DeepSeek-ViT encoder, up to 1,024 image tokens | claimed | [1], [3] |
| Checkpoint size | 510.31 GB (475.25 GiB) in 48 safetensors shards; Engram tensors in shards 47+48, 203,073,077,576 B (189.13 GiB on disk, 188.83 GiB tensor payload) | measured (HF API; local NAS archive) | [2], [4] |
| Checkpoint precision | FP8 E4M3 with 32x32 blocks and UE8M0 scales; routed experts MXFP4 (E2M1 + E8M0 scales); Engram FP8 | claimed (config and converter) | [3], [5] |
| Byte split | Experts 288.78 GB (measured from the Unsloth GGUF headers; those experts are bit-exact from the official checkpoint); Engram 202.76 GB / 188.83 GiB (measured); dense about 18.7 GB (estimate: 307.5 GB non-Engram minus 288.78 GB experts, where 307.5 = 510.31 - 202.8) | mixed | [2], [6] |
| Reasoning control | integer effort 1-100 | claimed | [1] |

## Changes against V4 Flash

All architecture values are read from the two `config.json` files (claimed by DeepSeek, measured from the files) [3], [9].

| Property | V4 Flash | V4.1 Flash (1017) | Source |
|---|---|---|---|
| Backbone parameters | 284B | 552B | [1] |
| Active parameters | 13B | 8B prefill / 16B decode | [1] |
| Layers | 43 | 40 (20 encoder + 20 decoder) | [3], [9] |
| Hidden size | 4096 | 5120 | [3], [9] |
| Routed experts per layer | 256 | 384 | [3], [9] |
| Attention compression ratios | alternating 4 and 128 | CSA2 modes, ratios 2 and 1 | [3], [9] |
| KV bytes per token | about 4x the V4.1 figure | 890 | [1] |
| Engram tables | none | 196B parameters on layers 1 and 14 | [1], [3] |
| Draft heads | 1 MTP layer | 3 MTP layers + DSpark drafter | [3], [9] |
| Vision | text only in this checkpoint | native image input | [1] |
| FP8 block size | 128 | 32 | [3], [9] |
| Checkpoint | 159.6 GB, 46 shards | 510.31 GB, 48 shards | [2], [10] |

## Engine support

| Engine | V4.1 Flash status (2026-12-03) | sm_120 (RTX PRO Blackwell) | This workstation | Source |
|---|---|---|---|---|
| llama.cpp (upstream) | `deepseek41` merged in PR #31086 on 2026-10-25 (release b11870); `conversion/deepseek41.py` writes MXFP4 experts bit-exact, Engram as BF16 and `kv_source_layers`; external Engram loading `--ple/--shard` since PR #31185 (2026-11-09, b12233). PR #28696 was closed unmerged on 2026-10-27. Stock master reads the Unsloth MXFP8 Engram table as F8_E4M3 and gives wrong output with no error (issue #31385); PR #33316 (open) proposes pass-through, and the Unsloth fork PR #332 (open) pins MXFP8. | Supported and runnable on this rig. Build with `-DCMAKE_CUDA_ARCHITECTURES=120`; add `--no-op-offload` when experts stay on CPU, or output is garbage (issue #32367). Measured 1-bit runs: 37.20 tok/s UD-IQ1_S on an RTX PRO 6000 Max-Q at `-ncmoe 9`, 95.2 GB VRAM (shi3z, 2026-10-31, measured); 76.0 tok/s UD-IQ1_S + DSpark on a GCE RTX PRO 6000 at `--n-cpu-moe 12` (hanxiao, measured). Measured here 2026-12-03: ISTA-DASLab IQ2_XS 2.25 bpw served with `--n-cpu-moe 20` and no `--ple` (the IQ4_NL Engram is the sixth split); 26.8 tok/s single stream maximum / 23.1 mean at default threads, 30.51 / 25.53 at `-t 16`, 109.8 tok/s aggregate at 32 requests (default 32 threads), 0 of 189 failed. No 3-bit run on one Blackwell card; the 4-bit UD-Q4_K_XL run above is measured here. | The runnable engine on 2026-12-03. ISTA-DASLab IQ2_XS 2.25 bpw with the IQ4_NL Engram is 265.82 GB (247.57 GiB) on disk, `--n-cpu-moe 20`, `-t 16`; measured 30.51 tok/s maximum / 25.53 mean single stream and 109.8 tok/s at 32 requests (2026-12-03), the aggregate measured at the default 32 threads. UD-Q4_K_XL + Q6_K Engram (459.2 GB / 427.7 GiB, `--n-cpu-moe 30`, 10 expert layers in VRAM) measured 16.2 / 54.7; its files were deleted on 2026-12-03. UD-Q8_K_XL + Q6_K Engram is 466.9 GB (434.8 GiB); estimate 13.0 tok/s (9.4-20.8). | [5], [6], [11]-[23], [62] |
| ik_llama.cpp | V4.1 merged in PR #2455 on 2026-09-21. PR #3055 (open, created 2026-11-30) is needed to load the Unsloth 1017 GGUFs (`ple.*` Engram layout). Issue #2519 (NaN logits / illegal memory access with MXFP4 experts on sm_120) is open, last comment 2026-10-15, no fix PR; the README warns against `-rtr` for hybrid CPU/GPU MoE. | Blocked by #2519 for MXFP4 experts, and the engine cannot load the Unsloth files until #3055 merges. | Not usable for this checkpoint on this card today. | [24]-[26] |
| Strata | V4.1 support existed only from v0.2.4 (2026-10-24) to v0.2.13 (2026-11-09), through the separate engine package `strata-dsv41` 0.1.59. The commit series ending in `f1fce328` ("DeepSeek out (7/7)", 2026-11-11) removed the build, packer, signing and feed generation; v0.2.14 (2026-11-15) is the first release that refuses a DeepSeek config (`retired.py` refuses arch `deepseek41`), and v0.2.24 (2026-12-02) still refuses it. The docs say: "Strata no longer runs DeepSeek V4.1-Flash. Version 0.2.13 was the last one that set it up and started it." The maintainer said on 2026-11-19 it would return; not delivered. Frozen sets: ISTA-DAS IQ1_M 1.75 bpw (121 GB main), IQ2_XXS 2.00 bpw (138 GB), IQ2_XS 2.25 bpw (155 GB), all below the 3-bit floor, and ISTA-DAS Coder 2.00 bpw with 192 of 384 experts per layer (72 GB), each needing 111 GB Engram + 8 GB drafter; Unsloth UD-Q8_K_XL, MXFP4 experts and BF16 dense, 508.4 GB including its Engram table, the only set at 3 bits or more. Last setup path: `./setup.sh --family deepseek41 --model ISTA-DAS-2.00bpw`, then `strata launch --family deepseek41 --model ist-das-2.25bpw --parallel 4`. | The frozen 0.1.59 CUDA package carries sm_86, sm_89, sm_120 and PTX compute_120, CUDA 13.0, minimum driver 580.65 (rig driver 621.14 clears it). Claimed about 100 tok/s on an RTX PRO 6000 Blackwell 96 GB with the pruned Coder set (maintainer, internal logs unpublished); no 96 GB measurement of the 2.00 or 2.25 bpw set. | Frozen path measured on WSL2 2026-12-04: Terminal 0.2.13 plus `strata-dsv41` 0.1.59 loads the ISTA 2.25 bpw set (reusing the local files, verified by SHA-256), ready in 70-75 s, correctness probes pass, single stream 35.9 max / 29.2 mean at 128 tokens and 50.8 mean at 256, aggregate 51.5 max / 45.5 mean at 32 requests against llama.cpp's 109.8; v0.2.24 still refuses a DeepSeek config. Best used for one or two concurrent requests. | [27]-[35] |
| SGLang | Supports the checkpoint on sm_120 only with 4 or 8 cards of 96 GB. Official recipe: 8x 96 GB, TP8 + EP8, Engram on the host, image `lmsysorg/sglang:nightly-dev-20261119-6b374a55` (first nightly with PR #45261, merged 2026-11-18). Measured by the cookbook: 160-303 tok/s single request (512 output tokens, 20K-120K prompt, DSpark), and 2,592 / 4,271 output tok/s at 32 / 128 concurrent. Four-card community kit (sybil-solutions): 196.4-231.6 tok/s single request at 275 W per card (measured by the kit). | Supported on 4 or 8 cards of 96 GB. Issue #31578 (SM120 sparse prefill) auto-closed 2026-09-21; PR #30272 (merged 2026-07-18) routes SM120 through the non-sparse prefill path, so the model serves. `--enable-paged-experts` is single-GPU and does not cover V4.1; `--cpu-offload-gb` routed-expert offload is PR #49829, open. | Cannot hold it. One PRO 6000: 307.5 GB of non-Engram weights (estimate: 510.31 - 202.8) against 102.7 GB VRAM, 3.0x over. PRO 6000 + PRO 5000 (96 + 72 GB nominal): 153.8 GB per stage (estimate: 307.5 / 2), 1.6x over the 96 GB card and 2.1x over the 72 GB card, and no peer-to-peer under WSL2. | [36]-[41] |
| FreeToken | V4.1 merged in main (PR #603, 2026-10-07; merge commit `127c8566`). The 1017 checkpoint served on one RTX 3090 24 GB, hybrid, at 22-24 tok/s (measured, issue #744, 2026-10-19). `ft bench serve` merged as PR #974 on 2026-12-03 (main `bd210ed`); it is absent from release v0.2.3. GGUF serving PR #890 (merged 2026-11-14) accepts the llama.cpp `deepseek41` layout but refuses the Unsloth UD-Q3_K_XL, UD-Q4_K_XL and UD-Q8_K_XL files because of their MXFP8 Engram tables. V4.1 expert banks raise `NotImplementedError("DeepSeek-V4.1 expert banks support TP=1 only")`; multi-GPU `--tp N` is PR #952, open. | Yes on this card class. PR #603 measured 40.52 / 40.68 tok/s on an RTX PRO 6000 Server Edition 96 GiB, 249 GiB host RAM, native Linux, batch 1, CUDA graph, 128 output tokens (hybrid, 4,188 expert slots, 5,572 KV pages; the bank total exceeds that host's RAM, so not all layers were pinned). No run on a 96 GB Blackwell card under WSL2. | Highest-estimate one-card path, unproven. Official 1017 checkpoint, expert banks in host RAM, Engram streamed from local NVMe; WSL2 pin budget 201.3 GiB against 268.95 GiB of banks; `--moe-cpu-layers auto` runs the pin probe; estimate 21.3 tok/s central (15-39), and the pin split moves it between about 16 and 23. The NVIDIA NVFP4 repack is not accepted: the V4.1 config hardcodes `expert_quant="ds_fp4"` and the layout is not in the known-good table (no run found). | [42]-[50] |
| vLLM | V4.1 merged in PR #56214 (2026-09-10). The 1017 NVFP4 needs PR #61530 (merged) for the MXFP4 Engram. Issue #56837 (no FlashInfer SM120 sparse-MLA kernel for topk 1152) is open; issue #56892 (CUDA graph capture on SM120) closed 2026-11-30. The two-card path is `vllm-exl3` with `diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000` (TP2; claimed 277-289 tok/s on 2x RTX PRO 6000). | Blocked by open #56837 for stock builds. The EXL3 kit carries its own patches and needs two 96 GB cards. | Not runnable on one card: the stock decode kernel is missing and capacity is 3.0x over. The EXL3 two-card kit needs two 96 GB cards, and this rig has one 96 GB card. | [51]-[57] |

## Fit on this workstation

Revised 2026-12-06. Workstation: RTX PRO 6000 Max-Q 96 GB (97,887 MiB) at nvidia-smi index 1; RTX PRO 5000 72 GB at nvidia-smi index 2, available to this campaign (a 63.5 GiB reading on it is the Star Colonel's own lock, not a foreign job); RTX PRO 4000 24 GB (24,467 MiB); 503.2 GiB WSL2 host RAM (measured); 1.1 TB free on the local cache disk (measured 2026-12-03); driver 621.14, nvcc 13.2; no GPU peer-to-peer under WSL2. Host-RAM expert pins measured 2026-12-05/06: NInfer 109,260 MiB (`--expert-host-mib 109260`); FreeToken 63.3 GiB (pinned share unmeasured).

### Checkpoint options

| Checkpoint | Size | Composition | Status | Source |
|---|---|---|---|---|
| Official 1017, `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e10` | 510.31 GB (475.25 GiB), 48 shards | MXFP4 experts 288.78 GB (measured), FP8 Engram 188.83 GiB tensor payload, dense at source precision | measured; the FreeToken path, not run on this rig; a NAS copy exists at `/mnt/nas-shared/models/deepseek-ai--DeepSeek-V4.1-Flash-1017` | [2], [4], [6] |
| NVIDIA `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` @ `3ae9c0d3` | 429.01 GB (399.55 GiB) | routed experts MXFP4 to NVFP4 bit-exact; Engram FP8 to MXFP4, lossy, 97.28 GiB | claimed near-source quality (GPQA-D 92.93 vs 92.77); needs vLLM PR #61530 or SGLang PR #47935; FreeToken's V4.1 config hardcodes `expert_quant="ds_fp4"` and the layout is not in the known-good table, so it does not accept the repack (no run found) | [54], [55], [56] |
| `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` UD-Q4_K_XL @ `dfcee0ec` | 500.7 GB native; 459.2 GB (427.7 GiB) with the Q6_K Engram | MXFP4 experts 288.78 GB (measured), dense 9.17 GB (Q8_0 + F32), Engram MXFP8 202.76 GB or the Q6_K 161.28 GB swap | no 2-bit tensor; measured 16.2 tok/s single stream maximum / 13.8 mean and 54.7 tok/s at 32 requests on this rig 2026-12-03; local copy 661.99 GB deleted 2026-12-03 | [6], [20], [62] |
| `unsloth` UD-Q8_K_XL | 508.4 GB native; 466.9 GB (434.8 GiB) with the Q6_K Engram | MXFP4 experts, BF16 dense about 16.9 GB | no 2-bit tensor; estimate 13.0 tok/s | [6] |
| `diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000` @ `df0e545f` | 345.6 GB (321.8 GiB) total; core pack 332 GB | EXL3 3.0 bpw experts, int4 Engram 111 GB / 103.29 GiB | two-card kit (vLLM + `vllm-exl3`, TP2); claimed 277-289 tok/s on 2x RTX PRO 6000; needs two 96 GB cards | [57] |
| `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` @ `65d53bc8` | 231-266 GB; IQ2_XS 265.82 GB (247.57 GiB) with the IQ4_NL Engram | IQ1_M / IQ2_XXS / IQ2_XS, 1.75-2.25 bpw; lowest IQ2_XS tensor 2.0625 bpw (header scan) | served: IQ2_XS 2.25 bpw measured 26.8 tok/s single stream maximum / 23.1 mean at default threads, 30.51 / 25.53 at `-t 16`, 109.8 tok/s at 32 requests, 0 of 189 failed; the 3-bit floor was replaced on 2026-12-03 by ACC-DSV-11-SERVED-ANYBIT (any bit width after a measured trial) | [58], [62] |
| `WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-NInfer-v3` @ `613071bf` | 77.15 GB (71.85 GiB) | NInfer artifact; ISTA's coding build, 192 of 384 routed experts a layer (7,680 experts), 61.50 GiB of routed experts; expert-pruned | served 2026-12-06: K1 114.05 tok/s mean at 512 tokens with DSpark, K2 28.80 per request at 8 and 291.9 mean aggregate at 32; fixed-set quality 60/60 | [68], [70] |
| `WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-NInfer-v3` @ `1554e6ca` | 125.82 GB (117.18 GiB); with the WaveCut Engram table 110.94 GB | 1-bit expert build, host expert residency | served 2026-12-06: T12 85.50 tok/s at 512, N-multi175 26.71 per request at 8 and 270.7 mean at 32; fixed-set quality 60/60 | [68], [70] |
| Converted ISTA 2.00 NInfer artifact | 146.49 GB (136.43 GiB) | the ISTA 2.00 set converted to NInfer format with the Unsloth DSpark Q8_0 drafter; derived locally, not archived as a separate checkpoint | served 2026-12-06: T3 76.73 tok/s at 512, 23.93 per request at 8; fixed-set quality 60/60 | [68], [70] |
| `ggml-org/DeepSeek-V4.1-Flash-1017-GGUF` | 298-335 GB | Q2_K / Q2_K_S | admissible after a measured trial (ACC-DSV-11-SERVED-ANYBIT) | [59] |

Per-tensor bit floor: under a literal no-2-bit-tensor reading, only UD-Q4_K_XL and UD-Q8_K_XL qualify among the Unsloth files. UD-Q3_K_XL carries 8.71 GB of IQ2_S, UD-IQ3_S 14.51 GB of IQ2_S and UD-IQ3_XXS 41.26 GB of IQ2_S/IQ2_XS/IQ2_XXS, measured from the GGUF split headers. A per-checkpoint reading would admit UD-IQ3_XXS at 394.7 GB with about 19.3 tok/s estimate (13.9-31.6) and 13 expert layers on the GPU. On 2026-12-03 the floor was replaced: ACC-DSV-8-CHECKPOINT-SERVED (3 bits or above) was rejected and ACC-DSV-11-SERVED-ANYBIT (any bit width, after a measured trial) took its place; the IQ2_XS 2.25 bpw run is that measured trial.

### Placements

Revised 2026-12-06.

- **NInfer on the PRO 6000 alone - the fastest measured path (2026-12-06)**: the Coder IQ2_XXS artifact (77.15 GB) runs with every routed expert in VRAM (`--expert-residency device`) at 75,338 MiB after load, 114.05 tok/s mean at 512 tokens with DSpark at 5 drafts, and at 32 lanes without the drafter 45.3 / 28.80 per request at 4 / 8 requests with 291.9 mean aggregate at 32. The IQ1_M 1.75 repack (125.82 GB) pins 109,260 MiB of experts in host RAM and keeps 28,664 MiB in VRAM, 85.50 tok/s at 512 with DSpark at 3 drafts, and 36.2 / 26.71 per request with 270.7 mean aggregate at 32 at 32 lanes. The converted ISTA 2.00 artifact (146.49 GB) serves 76.73 tok/s at 512 with the Unsloth DSpark drafter and the automatic expert cache
- **NInfer two cards and fixed expert cache - blocked**: the fixed cache is refused above the automatic size (T1, T13), and the two-card layout hangs in expert delivery under CUDA graphs (T4, T17)
- **llama.cpp on the PRO 6000 alone - the 2026-12-03 path, superseded for speed**: ISTA-DASLab IQ2_XS 2.25 bpw with the IQ4_NL Engram, `--n-cpu-moe 20`, `--no-op-offload`, `-t 16`; 265.82 GB (247.57 GiB) on disk, 80,774 MiB VRAM; measured 30.51 tok/s maximum / 25.53 mean single stream and 109.8 tok/s at 32 requests (2026-12-03), the aggregate measured at the default 32 threads. The earlier UD-Q4_K_XL + Q6_K Engram placement (`--n-cpu-moe 30`, 10 expert layers in VRAM) measured 16.2 / 54.7; its 661.99 GB on disk were deleted on 2026-12-03
- **llama.cpp on the pair (2026-12-06)**: ISTA 2.00 with all experts in VRAM (`-ts 96,72 --n-cpu-moe 0`), 62.07 tok/s mean at 512 without the drafter (T15) and 68.05 with it (T19); T15 holds 27.63 per request at 8 and 160.5 mean aggregate at 32
- **Strata on two cards (2026-12-06)**: ISTA 2.00, all 15,744 experts in VRAM, 67.20 tok/s at 512 (T8); the one-card control repeated at 54.43 against 59.2 on 2026-12-04 (-8.1 percent). At context: 256k loaded on one and two cards and 512k on two cards, all experts in VRAM at 512k, 6,298 MiB free on the PRO 6000 and 792 MiB on the PRO 5000
- **FreeToken on the PRO 6000 alone - unproven**: the GPU holds the dense weights read per token (8.52 GB estimate), the KV cache (890 B/token claimed) and the expert cache; host RAM holds 268.95 GiB of expert banks (estimate: 40 x 384 x 18.80 MB); the 188.83 GiB Engram table stays on local NVMe and is read 48 rows x 264 B = 12,672 B per token through io_uring or a pread pool with `O_DIRECT` (measured from source)
- The WSL2 pin budget is 201.3 GiB (measured: 40% of 503.2 GiB) against 268.95 GiB of banks, so a plain boot aborts at `_check_pin_budget`; `--moe-cpu-layers auto` runs the pin probe, pins middle-out until `cudaHostRegister` fails, gives back 3 GiB, and `mlock`s the rest; pinned layers keep a device address, locked layers decode on the CPU, and `FREETOKEN_PIN_BUDGET_GB` sets a lower budget
- **FreeToken across two cards - blocked**: PR #952 (`--tp N`) is open, and V4.1 expert banks raise TP=1 only
- **SGLang and vLLM - blocked**: one card cannot hold 307.5 GB of non-Engram weights (3.0x over), the smallest verified SGLang layout is 4x 96 GB, and stock vLLM lacks the SM120 decode kernel (issue #56837)
- **EXL3 3bpw - needs two 96 GB cards**: the TP2 kit is claimed at 277-289 tok/s on two 96 GB cards; this rig has one 96 GB card and one 72 GB card, and the kit never answered a request under WSL2 (E31-H121)

### Decode numbers

| Path | Hardware and method | Decode | Label |
|---|---|---|---|
| NInfer, WaveCut Coder IQ2_XXS, DSpark 5 drafts, 8 lanes | this PRO 6000 Max-Q under WSL2, 512 completion tokens, three rounds | 114.05 tok/s mean / 115.43 max; 111.84 mean at 256 and 109.67 at 128 | measured (this rig, 2026-12-06) [68] |
| NInfer, WaveCut IQ1_M 1.75, DSpark 3 drafts, 8 lanes | this PRO 6000 Max-Q under WSL2, 512 completion tokens, three rounds | 85.50 tok/s mean / 87.1 max; 80.61 mean at 256 and 74.73 at 128 | measured (this rig, 2026-12-06) [68] |
| NInfer, converted ISTA 2.00 + Unsloth DSpark, 8 lanes | this PRO 6000 Max-Q under WSL2, 512 completion tokens, three rounds | 76.73 tok/s mean / 77.8 max; 62.6 mean at 128 | measured (this rig, 2026-12-06) [68] |
| NInfer, WaveCut Coder IQ2_XXS, no drafter, 32 lanes | this PRO 6000 Max-Q under WSL2, 32 concurrent, 512 completion tokens | 83.77 single-stream reading; 28.80 per request at 8 and 291.9 mean / 299.4 max aggregate at 32 | measured (this rig, 2026-12-06) [68] |
| Strata 0.2.13, ISTA 2.00, two cards, DSpark | this PRO 6000 + PRO 5000 under WSL2, 512 completion tokens, three rounds | 67.20 tok/s mean / 69.7 max; 60.97 mean at 256 and 50.7 at 128 | measured (this rig, 2026-12-05/06) [68] |
| llama.cpp c1d3746, ISTA 2.00, two cards | this PRO 6000 + PRO 5000 under WSL2, 512 completion tokens, three rounds | 62.07 tok/s mean without the drafter (T15), 68.05 with it (T19) | measured (this rig, 2026-12-06) [68] |
| FreeToken, official 1017 | RTX PRO 6000 Server Edition 96 GiB, 249 GiB RAM, native Linux, hybrid, batch 1, CUDA graph, 128 output tokens | 40.52 / 40.68 tok/s | measured (PR #603, 2026-10-05) |
| FreeToken, official 1017 | RTX 3090 24 GB, 1 TB DDR4-2666, hybrid | 22-24 tok/s fast mode; 10.6-13 with a foreign thread on a CPU-MoE pool core | measured (issue #744, 2026-10-19) |
| FreeToken, pre-1017 | L20 48 GB, hybrid | 25.7 tok/s | measured (lcz.me, 2026-10-16) [60] |
| FreeToken, official 1017 | this PRO 6000 Max-Q under WSL2 | 21.3 tok/s central (15-39); about 16-23 by pin split; about 20 after the DEF-ENV-12 throttle pattern | estimate |
| llama.cpp ISTA IQ2_XS 2.25 bpw | this PRO 6000 Max-Q under WSL2, default 32 threads, 128 completion tokens, three rounds | 26.8 tok/s max / 23.1 mean | measured (this rig, 2026-12-03) [62] |
| llama.cpp ISTA IQ2_XS 2.25 bpw, `-t 16` | this PRO 6000 Max-Q under WSL2, 128 completion tokens, three rounds | 30.51 tok/s max / 25.53 mean | measured (this rig, 2026-12-03) [62] |
| llama.cpp ISTA IQ2_XS 2.25 bpw, 32 concurrent, default 32 threads | this PRO 6000 Max-Q under WSL2, 256 completion tokens per request, three rounds | 109.8 tok/s aggregate max / 109.0 mean; 0 of 189 failed | measured (this rig, 2026-12-03) [62] |
| llama.cpp UD-Q4_K_XL + Q6_K | this PRO 6000 Max-Q, `--n-cpu-moe 30`, 10 expert layers on the GPU | 16.2 max / 13.8 mean single stream; 54.7 max / 54.1 mean at 32 requests | measured (this rig, 2026-12-03; files deleted 2026-12-03) [62] |
| llama.cpp UD-Q8_K_XL + Q6_K | this PRO 6000 Max-Q, 10 expert layers on the GPU | 13.0 tok/s central (9.4-20.8) | estimate |
| llama.cpp UD-IQ1_S | RTX PRO 6000 Max-Q, `-ncmoe 9`, 95.2 GB VRAM | 37.20 tok/s | measured (shi3z, 2026-10-31) |
| llama.cpp UD-IQ1_S + DSpark | GCE RTX PRO 6000 96 GB, 180 GiB RAM, `--n-cpu-moe 12` | 76.0 tok/s | measured (hanxiao) |
| NInfer, WaveCut IQ1_M 1.75, 512k context, bf16 KV, one card | this PRO 6000 Max-Q under WSL2, 320,052-token prompt with a passkey at 50 percent depth, `max_tokens` 1024 | 98.7 tok/s decode after a 166.1 s first token | measured (this rig, 2026-12-06) [69] |
| Strata 0.2.13.1, ISTA 2.00, 512k context, two cards | this PRO 6000 + PRO 5000 under WSL2, 320,052-token prompt with a passkey at 50 percent depth, `max_tokens` 1024 | 72.8 tok/s decode after a 190.3 s first token | measured (this rig, 2026-12-06) [69] |
| Strata 0.2.13.1, ISTA 2.00, 256k context | this PRO 6000 + PRO 5000 and the PRO 6000 alone under WSL2, 160,062-token prompt with a passkey at 50 percent depth, `max_tokens` 1024 | 79.8 tok/s two cards / 89.7 one card, after 87.5 s / 70.7 s first tokens | measured (this rig, 2026-12-06) [69] |

The 256-token means in the Coder DSpark, IQ1_M DSpark and Strata rows were measured on 2026-12-07 by the single256 workflow (`tmp/workflows/single256/`, `logs/comfort-*-256.csv`); [68] does not carry them.

### Storage

- The 1017 checkpoint is 510.31 GB; the download runs into `/home/lab/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017` on a disk with 1.1 TB free (measured 2026-12-03). A NAS copy exists at `/mnt/nas-shared/models/deepseek-ai--DeepSeek-V4.1-Flash-1017` (48 shards, `du -sb` 510,311,074,523 B, measured)
- The Engram tables must stay on local NVMe: NAS reads measured 4 MB/s on 2026-09-14, about 35 hours for 510 GB and unusable for per-token row reads
- Rule: every model downloaded to local NVMe is later uploaded to the NAS archive; the campaign checkpoint is archived after the sweep
- Host RAM threshold: the project storage rule requires the Star Colonel's approval before a model above 256 GB is committed to host RAM. FreeToken commits 268.95 GiB of banks; the ISTA llama.cpp placement keeps 20 of 40 expert layers on the CPU, and the deleted UD-Q4_K_XL placement committed 427.7 GiB

## Campaign measurements

Revised 2026-12-06. The maximum-performance campaign ran from 2026-12-05 22:09 to 2026-12-06 20:10 on GPU 1 (RTX PRO 6000 Max-Q, 97,887 MiB) and the PRO 5000 pair under WSL2; it screened 28 single-user configurations and 11 many-user configurations across Strata 0.2.13 (engine `strata-dsv41` 0.1.59), NInfer `ninfer-serve` 2026-12-03.2 and llama.cpp 1.1.0-dev (commit `c1d3746`), on five builds: ISTA 2.00 IQ2_XXS, ISTA 2.25 IQ2_XS, the WaveCut IQ1_M 1.75 repack, the WaveCut Coder IQ2_XXS artifact and the converted ISTA 2.00 NInfer artifact. All values in this section are measured on this rig on 2026-12-05 or 2026-12-06 unless another date is named [68]. The 2026-12-03 llama.cpp campaign remains the record of that engine: UD-Q4_K_XL 16.2 max / 13.8 mean and ISTA 2.25 26.8 / 23.1 mean at default threads, 30.51 / 25.53 at `-t 16`, and 109.8 tok/s aggregate at 32 requests [62].

| Run | Checkpoint | Serve settings | Single stream at 512 | Many users | Disk |
|---|---|---|---:|---|---:|
| K1 | WaveCut Coder IQ2_XXS + DSpark | 8 lanes, DSpark 5 drafts, every expert on the device | 114.05 mean / 115.43 max; 111.84 mean at 256 and 109.67 at 128 | 44.5 per request at 4, 27.68 at 8, 0.45 s wait; 229.9 mean at 32 (72 of 96 served) | 77.15 GB |
| T12 | WaveCut IQ1_M 1.75 + DSpark | 8 lanes, DSpark 3 drafts, 109,260 MiB host pin | 85.50 mean / 87.1 max; 80.61 mean at 256 and 74.73 at 128 | 35.1 at 4, 26.03 at 8, 2.2 s; 233.8 mean at 32 (72 served) | 236.76 GB with Engram |
| T3 | Converted ISTA 2.00 + Unsloth DSpark | 8 lanes, DSpark 3 drafts, automatic cache | 76.73 mean / 77.8 max; 62.6 mean at 128 | 32.6 at 4, 23.93 at 8, 2.7 s; 202.6 mean at 32 (72 served) | 146.49 GB |
| T8 | ISTA 2.00, Strata | two cards, DSpark on, confidence 0.5 | 67.20 mean / 69.7 max; 60.97 mean at 256 and 50.7 at 128 | queue: 34.8 at 4, 19.8 at 8 with 31.8 s wait; 50.8 mean at 32 | 248.83 GB with Engram |
| T15 | ISTA 2.00, llama.cpp | two cards, all experts in VRAM | 62.07 mean / 62.73 max | 36.3 at 4, 27.63 at 8, 0.28 s; 160.5 mean at 32 | 248.83 GB with Engram |
| K2 | WaveCut Coder IQ2_XXS, no drafter | 32 lanes, every expert on the device | 83.77 single-stream reading | 45.3 at 4, 28.80 at 8, 0.122 s; 291.9 mean / 299.4 max at 32, 189 of 189 served | 77.15 GB |

- K1 is the only measured build above the 100 tok/s target: 114.05 mean at 512 tokens, 115.43 max, decode-only 114.86, with 111.84 at 256 and 109.67 at 128; the artifact answered both probes and its drafter accepted 69.2 percent of drafts (286 of 413). Draft depth 5 is the best measured: depth 4 lost 0.4 percent and depth 6 is refused at load
- T12 is the best unpruned single stream at 85.50, 14.5 tok/s from the target, with 80.61 at 256 and 74.73 at 128; it is a 1-bit build, and its fixed-set quality is 60/60 (see Publisher quality below). The best 2-bit-class full-model screen is T3 at 76.73 on the converted ISTA 2.00 set
- T8 is the best answer-preserving Strata result at 67.20; S-faster at 71.18 is 5.9 percent above it but removes a routed expert per token and changes answers, so it is recorded and never recommended
- K2 leads every many-user reading: 45.3 tok/s per request at 4, 28.80 at 8 with a 0.122 s wait, and 299.4 max / 291.9 mean aggregate at 32; 189 of 189 requests served, half-rate point (4, 45.3). The drafter runs K1 and T12 cap at 8 lanes: K1 reads 27.68 per request at 8, and its level-32 aggregate covers 72 served requests after 24 HTTP 429 refusals, so it is not comparable to a 189-served run
- Among the full, unpruned builds the many-user leader is N-multi175 on the IQ1_M repack at 36.2 / 26.71 per request with 270.7 mean aggregate at 32; llama.cpp T15 holds 27.63 per request at 8 with 160.5 mean at 32
- Controls: S0 repeated report 20's one-card command at 54.43 against 59.2 on 2026-12-04 (-8.1 percent); N0 repeated report 23's plan 2 at 44.67 against 50.8 on 2026-12-05 (-12.1 percent). The host was slower this round; every NInfer and Coder comparison is same-day on 2026-12-06, and the Strata trials of 2026-12-05/06 are read against S0
- Quality: the WaveCut IQ1_M 1.75 build, the converted ISTA 2.00 build and the WaveCut Coder build each answered the fixed 60-item set at 60/60, equal to the hosted full-precision API's 60/60 [70]
- The 2026-12-06 winners stand: K1 for one user, K2 for many users, T12 for one user among the unpruned builds

## Working-comfort ranking

Added 2026-12-05. Revised 2026-12-06 with the maximum-performance results. Every measured build keeps its recipe; the ranking names one winner per workload by how comfortable the model is to work with. The Star Colonel's criterion of 2026-12-05, verbatim: "I want to keep all recipes, but I want you to tell me what is the best; and main important point is - how comfortable it is to work with the model; as close to 100 tok/s on single thread as possible for single user work, as high steady performance despite threads - for multi-agent and multi user work; that distinction matters". His ruling of the same day stands: 1-bit builds are measured and recorded, and bit width alone never rules a build out; the quality basis was extended on 2026-12-06 by the fixed 60-item set, because ACC-DSV-26-BIT-QUALITY requires the 1-bit build's quality to be measured locally before its recommendation [70]. Every local row ran `src/scripts/bench_saturation.py` on this rig with an about 488-token prompt, 512 completion tokens, temperature 0 and three rounds per level [64], [65], [68].

### Single user

One request running alone: the single-stream mean at 512 completion tokens (level 1 of the sweep) against the 100 tok/s target.

| Engine, cards | Build | Single-stream mean tok/s | Share of the 100 tok/s target | Date | Source |
|---|---|---:|---:|---|---|
| Hosted DeepSeek API `deepseek-flash`, reference only | DeepSeek's own weights | 162.6 | 163% | 2026-12-05 | [66] |
| NInfer + DSpark 5 drafts, 8 lanes, PRO 6000 | WaveCut Coder IQ2_XXS | 114.05 | 114% | 2026-12-06 | report 25 [68] |
| NInfer + DSpark 3 drafts, 8 lanes, PRO 6000 | WaveCut IQ1_M 1.75 | 85.50 | 86% | 2026-12-06 | report 25 [68] |
| NInfer, no drafter, 32 lanes, PRO 6000 | WaveCut Coder IQ2_XXS | 83.77 (single-stream reading) | 84% | 2026-12-06 | report 25 [68] |
| NInfer + DSpark 3 drafts, 8 lanes, PRO 6000 | Converted ISTA 2.00 | 76.73 | 77% | 2026-12-06 | report 25 [68] |
| Strata 0.2.13, PRO 6000 + PRO 5000 | ISTA 2.00 | 67.20 | 67% | 2026-12-06 | report 25 [68] |
| llama.cpp c1d3746, PRO 6000 + PRO 5000 | ISTA 2.00 | 62.07 | 62% | 2026-12-06 | report 25 [68] |
| Strata 0.2.13, PRO 6000 (S0 control) | ISTA 2.00 | 54.43 | 54% | 2026-12-05 | report 25 [68] |
| NInfer, no drafter (N0 control) | WaveCut IQ1_M 1.75 | 44.67 | 45% | 2026-12-06 | report 25 [68] |

- Winner: NInfer on the WaveCut Coder IQ2_XXS artifact at 114.05 tok/s, 114% of the target, the only measured build above 100. It is expert-pruned (192 of 384 routed experts a layer); its publisher reports SWE-bench Verified 77.00 and LiveCodeBench v6 88.57 against the release's 81.20 and 89.71 and recommends the unpruned releases for general use, and its fixed-set 60/60 covers 12 short code snippets [70]
- The best unpruned single stream is T12 at 85.50 (86%), a 1-bit build whose fixed-set quality is 60/60; its recommendation rests on that measurement, and bit width alone never rules a build out
- The best 2-bit-class full-model screen is T3 at 76.73 (77%) on the converted ISTA 2.00 set
- The best Strata result is T8 at 67.20; S-faster at 71.18 changes answers and is never recommended
- The hosted API row is DeepSeek's own service, measured single stream only with the first-token wait included; it is a reference for the target, not a local option
- No local build other than K1 reaches 100 tok/s

### Multi-agent and multi-user

Several requests at once: the per-request mean at 4 and 8 concurrent requests, the mean first-token wait at 8 and the aggregate at 32, all at 512 completion tokens.

| Engine, cards | Build | Per-request mean at 4 / 8, tok/s | Mean first-token wait at 8, s | Aggregate max / mean at 32, tok/s | Half-rate | Date | Source |
|---|---|---:|---:|---:|---|---|---|
| NInfer, no drafter, 32 lanes, PRO 6000 | WaveCut Coder IQ2_XXS | 45.3 / 28.80 | 0.122 | 299.4 / 291.9 | (4, 45.3) | 2026-12-06 | [68] |
| NInfer + DSpark 5 drafts, 8 lanes, PRO 6000 | WaveCut Coder IQ2_XXS | 44.5 / 27.68 | 0.45 | 230.3 / 229.9 (72 of 96 served) | (2, 63.3) | 2026-12-06 | [68] |
| llama.cpp c1d3746, PRO 6000 + PRO 5000 | ISTA 2.00 | 36.3 / 27.63 | 0.28 | 164.6 / 160.5 | (4, 40.3) | 2026-12-06 | [68] |
| NInfer, no drafter, 32 lanes, PRO 6000 | WaveCut IQ1_M 1.75 | 36.2 / 26.71 | 2.0 | 284.2 / 270.7 | (8, 26.71) | 2026-12-06 | [68] |
| NInfer + DSpark 3 drafts, 8 lanes, PRO 6000 | Converted ISTA 2.00 | 32.6 / 23.93 | 2.7 | 209.3 / 202.6 (72 of 96 served) | (2, 38.8) | 2026-12-06 | [68] |
| Strata 0.2.13, PRO 6000 + PRO 5000, queue | ISTA 2.00 | 34.8 / 19.8 | 31.8 | 52.2 / 50.8 | (4, 34.8) | 2026-12-06 | [68] |
| Strata 0.2.13, PRO 6000 + PRO 5000, `--parallel 8` | ISTA 2.00 | 28.2 / 13.3 | 4.9 | 114.4 / 113.9 | (2, 42.4) | 2026-12-06 | [68] |

- Winner: NInfer on the WaveCut Coder IQ2_XXS artifact without the drafter at 32 lanes (K2), 28.80 tok/s per request at 8 with a 0.122 s wait and 291.9 mean / 299.4 max aggregate at 32; 189 of 189 served. Its per-request curve is 83.1, 63.8, 45.3, 28.8, 14.2 and 9.1 tok/s from level 1 to 32, and its half-rate point is (4, 45.3). The same expert-pruned caveat applies
- Among the full, unpruned builds, llama.cpp T15 is ahead per request at 8 (27.63 against N-multi175's 26.71), and N-multi175 is ahead on aggregate (270.7 against 160.5); N-multi175's half-rate point is (8, 26.71). Both are steady
- The drafter configurations cap at 8 lanes and refuse level 32 with 24 HTTP 429 (K1, T3 and N-single175), so their level-32 aggregates cover 72 served requests and are not comparable to a 189-served run
- Strata is not steady: it answers one request at a time in arrival order (report 19), so its per-request mean under concurrency is high only because the first requests in the queue finish early (34.8 at 4), and its first-token wait grows with the queue (31.8 s at 8). `--parallel 8` converts the queue into shared decode: it cuts the wait to 4.9 s and raises the 32-request aggregate from 50.8 to 113.9, at a cost of 19.8 to 13.3 tok/s per request at 8
- Every build's fixed-set quality is 60/60 (report 27 [70]), and the 1.75-bit build passed 8 of 8 runs of one agent task, so E31-H145's observed agentic pass-rate gap is 0 points or less for any full-model result and Confirmed, and a true gap of up to about 31 points, past the 25-point refutation line, is not excluded (report 29 [73]); the winners are K1 for one user, K2 for many users; among the unpruned builds, T12 for one user and N-multi175 on the 32-request aggregate

## Publisher quality per build

Added 2026-12-05. ISTA-DASLab model card, "Results" and "Available files" sections, read 2026-12-05 [67]; publisher's figures, not measured here.

| Variant | bpw | AIME25 | GPQA-D | LCB v6 | Task average | Recovery | Card note |
|---|---|---:|---:|---:|---:|---:|---|
| Base (FP8 / FP4) | n/a | 100.00 | 90.91 | 89.71 | 93.54 | 100.0% | - |
| GSQ-RCO IQ1_M | 1.75 | 100.00 | 88.38 | 88.57 | 92.32 | 98.7% | Smallest |
| GSQ-RCO IQ2_XXS | 2.00 | 100.00 | 90.91 | 89.71 | 93.54 | 100.0% | Recommended; closest to the base model |
| GSQ-RCO IQ2_XS | 2.25 | 100.00 | 90.40 | 89.71 | 93.37 | 99.8% | none |

- Conditions: "All numbers in this card were measured at reasoning effort 50." The card does not state the harness, the sample counts or the seeds, and gives no evaluation date
- The card gives no KL-divergence, perplexity or top-token agreement figure for any variant
- By the card, the IQ2_XXS 2.00 set recovers 100.0% and the IQ2_XS 2.25 set 99.8%; the 2026-12-06 winners are the WaveCut artifacts, not these ISTA files, so the card's figures are context for them
- Unsloth disputes the IQ2_XXS figures and publishes AIME25 about 95.2 and a task average of 83.68 for the same build (`refresh-2026-12-03/checkpoints.md` [61])
- The NInfer rows used WaveCut's repack `WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-NInfer-v3` (125,824,667,392 B), not ISTA's GGUF file; whether the card's IQ1_M figures carry over to the repack is unchecked, and the repack's local fixed-set result is 60/60 below
- The ISTA 2.00 bpw set is not 2-bit in every routed-expert tensor: its scanned shard 2 stores 29 of its 36 routed-expert tensors as IQ1_M (1.75 bpw) and 7 as IQ2_XXS (header scan, report 07 line 64 [64])
- The 2026-12-05 statement that no local quality test runs is superseded on 2026-12-06 by the fixed 60-item set below; the two arithmetic probes remain the per-server load check (2+2 → 4, 1234*2 → 2468)

### Local fixed set and the Qwen comparison, 2026-12-06

Added 2026-12-06. The fixed set has 60 exact-answer items (arithmetic 24, conversion 12, code 12, fact 12), scored by the last `ANSWER:` line, exact match; the hosted full-precision DeepSeek API scored 60/60, the set's ceiling [70]. The WaveCut IQ1_M 1.75 build, the NInfer build on the converted ISTA 2.00 set and the WaveCut Coder IQ2_XXS build each scored 60/60 = 100.0%, 0.0 points below the hosted reference and inside the 5-point band of E31-H142; the 1-bit build's recommendation condition is met on this set. One run per build, exact-match scoring and the ceiling bound what the equality shows [70].

Qwen3.8-Flash-Next on Strata IQ3_S answered the same 60 items at 60/60 = 100.0%, a tie with every DeepSeek build and with the hosted reference; the set detects no quality lead in either direction [71]. On public full-precision scores DeepSeek leads AA Intelligence Index v5.0.2 32 against 28 and LiveBench Overall 81.11 against 76.19. The Star Colonel ruled on 2026-12-07 that a tie on the fixed local set is broken by the public full-precision lead, so DeepSeek V4.1 Flash stays the served model and ACC-DSV-27 is closed on that rule. Qwen measures 187.1 tok/s decode at 100 tokens on the recipe's v0.1.44.1 install, not a 512-token reading; the DeepSeek Coder build's 114.05 tok/s at 512 tokens is above the 100 tok/s floor, so DeepSeek stays at satisfactory speed. Qwen 4 has no distinct checkpoint in the saved data; Qwen3.8-Flash-Next is the Qwen 4 family model (Qwen4Exp), and a separate release is unmeasured [71].

## Open questions

Revised 2026-12-06: the campaign settled the served path as NInfer, so the earlier FreeToken, vLLM, Max-Q throttle and Strata-return items no longer bear on the model choice; two questions remained open, and the second was answered on 2026-12-07.

1. Does GLM-5.3-Flash beat DeepSeek V4.1 Flash on this rig? The DeepSeek campaign ran no GLM trial; ACC-GLM-29-FLASH-STUDY registers the checkpoints that fit the pair (EXL3 3.05 bpw 116 GiB, Unsloth UD-Q3_K_XL 137.4 GiB, Maya-L 145.6 GiB), and the measured speed and quality against DeepSeek decide the served model
2. Does the 1.75-bit build keep the full model's agentic pass rate? Answered 2026-12-07 for one task: E31-H145 ran the WaveCut IQ1_M build 8 times on jupyterlab-hello-anim under the DeepSeek Harness, and it passed 8 of 8 with no infrastructure failure. The hosted full-precision arm ran no trial (HTTP 402, no credit) and was dropped by the Star Colonel, so the observed pass-rate gap is 0 percentage points or less for any hosted result, inside the 10-point confirmation band: Confirmed. It is a ceiling result at default sampling; one run is 12.5 points, 8 of 8 is compatible with a true pass rate down to 68.8 percent, so a true gap of up to about 31 points, past the 25-point refutation line, is not excluded, and harder tasks are unmeasured [73]

## Sources

All web sources were read on 2026-12-03 except [67], read on 2026-12-05. Each local source carries its read or measurement date.

1. DeepSeek-V4.1-Flash-1017 model card - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
2. HF model API, 1017 (files, sizes, revisions) - https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1017?blobs=true
3. DeepSeek-V4.1-Flash-1017 `config.json` - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/config.json
4. Local NAS archive `/mnt/nas-shared/models/deepseek-ai--DeepSeek-V4.1-Flash-1017` (48 shards, `du -sb` 510,311,074,523 B, config sha256 `8be45ce0...`) - local, read 2026-12-03
5. llama.cpp converter `conversion/deepseek41.py` - https://github.com/ggml-org/llama.cpp/blob/master/conversion/deepseek41.py
6. Unsloth GGUF repository and API - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF ; https://huggingface.co/api/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF?blobs=true
7. DeepSeek-V4.1-Flash (09-10) model card - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
8. HF model API, V4.1-Flash (09-10) - https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash?blobs=true
9. DeepSeek-V4-Flash `config.json` - https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json
10. HF model API, V4 Flash - https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4-Flash?blobs=true
11. llama.cpp PR #31086, model: DSV4.1 flash (merged 2026-10-25) - https://github.com/ggml-org/llama.cpp/pull/31086
12. llama.cpp PR #31185, external PLE loading (merged 2026-11-09) - https://github.com/ggml-org/llama.cpp/pull/31185
13. llama.cpp PR #33316, MXFP8 pass-through (open) - https://github.com/ggml-org/llama.cpp/pull/33316
14. llama.cpp issue #31385, 1017 GGUF load and output failures - https://github.com/ggml-org/llama.cpp/issues/31385
15. llama.cpp issue #32367, sm_120 garbage with op offload - https://github.com/ggml-org/llama.cpp/issues/32367
16. llama.cpp issue #30944, cached-prefix corruption - https://github.com/ggml-org/llama.cpp/issues/30944
17. llama.cpp PR #28696 (closed unmerged 2026-10-27) - https://github.com/ggml-org/llama.cpp/pull/28696
18. llama-server README - https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
19. Unsloth run guide - https://unsloth.ai/docs/models/deepseek-v4.1-flash
20. Unsloth Engram README - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/blob/main/engram/README.md
21. Unsloth fork PR #332, dsv41-mxfp8-pin (open) - https://github.com/unslothai/llama.cpp/pull/332
22. shi3z, UD-IQ1_S on RTX PRO 6000 Max-Q, 2026-10-31 - https://github.com/shi3z/deepseekv4.1-a100-custom/blob/1389c9aec45f074dfc647ad6bb6e71111f23083d/results/gguf_iq1s_zeta/README.md
23. hanxiao, GCE 96 GB recipe - https://github.com/hanxiao/low-budget-high-performance/blob/main/recipes/g4-full.md
24. ik_llama.cpp issue #2519, MXFP4 NaN on sm_120 - https://github.com/ikawrakow/ik_llama.cpp/issues/2519
25. ik_llama.cpp PR #3055, load Unsloth GGUFs (open) - https://github.com/ikawrakow/ik_llama.cpp/pull/3055
26. ik_llama.cpp README - https://github.com/ikawrakow/ik_llama.cpp
27. Strata v0.2.13 release - https://github.com/Niko1221/Strata/releases/tag/v0.2.13
28. Strata v0.2.14 release - https://github.com/Niko1221/Strata/releases/tag/v0.2.14
29. Strata v0.2.24 release - https://github.com/Niko1221/Strata/releases/tag/v0.2.24
30. Strata `docs/DEEPSEEK41.md` at main - https://github.com/Niko1221/Strata/blob/main/docs/DEEPSEEK41.md
31. Strata `docs/DEEPSEEK41.md` at v0.2.13 - https://github.com/Niko1221/Strata/blob/v0.2.13/docs/DEEPSEEK41.md
32. Strata removal commit `f1fce328`, "DeepSeek out (7/7)" - https://github.com/Niko1221/Strata/commit/f1fce328631653471f56252bbcd605037c0ab5c1
33. Strata `terminal/strata_control/retired.py` at main - https://github.com/Niko1221/Strata/blob/main/terminal/strata_control/retired.py
34. Strata v0.2.24 feed, frozen dsv41 0.1.59 member - https://github.com/Niko1221/Strata/releases/download/v0.2.24/strata-feed.json
35. Strata issue #6072, maintainer comment of 2026-11-19 - https://github.com/Niko1221/Strata/issues/6072
36. SGLang DeepSeek-V4.1 cookbook - https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx
37. SGLang PR #45261 (merged 2026-11-18) - https://github.com/sgl-project/sglang/pull/45261
38. SGLang PR #30272 (merged 2026-07-18) - https://github.com/sgl-project/sglang/pull/30272
39. SGLang issue #31578 (auto-closed 2026-09-21) - https://github.com/sgl-project/sglang/issues/31578
40. SGLang PR #49829, `--cpu-offload-gb` routed experts (open) - https://github.com/sgl-project/sglang/pull/49829
41. sybil-solutions 4x RTX PRO 6000 kit - https://github.com/sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000
42. FreeToken PR #603, V4.1 text and vision serving (merged 2026-10-07) - https://github.com/FlashML-org/FreeToken/pull/603
43. FreeToken PR #742, pin probe and locked-layer fetch (merged 2026-10-20) - https://github.com/FlashML-org/FreeToken/pull/742
44. FreeToken PR #890, V4.1 GGUF serving (merged 2026-11-14) - https://github.com/FlashML-org/FreeToken/pull/890
45. FreeToken PR #952, multi-GPU (open) - https://github.com/FlashML-org/FreeToken/pull/952
46. FreeToken PR #974, `ft bench serve` (merged 2026-12-03) - https://github.com/FlashML-org/FreeToken/pull/974
47. FreeToken issue #744, 1017 on RTX 3090 - https://github.com/FlashML-org/FreeToken/issues/744
48. FreeToken issue #745, 1017 load failure on the Desktop bundle - https://github.com/FlashML-org/FreeToken/issues/745
49. FreeToken `docs/models.md` - https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/models.md
50. FreeToken source at `bd210ed` - https://github.com/FlashML-org/FreeToken/tree/bd210ed115744c02e7d4f96d61b1e4b8b34278c1
51. vLLM PR #56214, support DeepSeek-V4.1-Flash (merged 2026-09-10) - https://github.com/vllm-project/vllm/pull/56214
52. vLLM issue #56837, no FlashInfer SM120 sparse-MLA kernel for topk 1152 - https://github.com/vllm-project/vllm/issues/56837
53. vLLM issue #56892, CUDA graph capture on SM120 (closed 2026-11-30) - https://github.com/vllm-project/vllm/issues/56892
54. vLLM PR #61530 and SGLang PR #47935, MXFP4 Engram - https://github.com/vllm-project/vllm/pull/61530 ; https://github.com/sgl-project/sglang/pull/47935
55. NVIDIA `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` model card - https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4
56. HF model API, NVIDIA NVFP4 - https://huggingface.co/api/models/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4?blobs=true
57. diffbot EXL3 3bpw 2x kit - https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000
58. ISTA-DASLab GSQ-RCO GGUF - https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF
59. ggml-org 1017 GGUF - https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1017-GGUF
60. L20 48 GB FreeToken V4.1 benchmark post (2026-10-16) - https://lcz.me/topic/2356?lang=zh-CN
61. Local refresh reports, read 2026-12-03 - `reports/research/deepseek-v41/refresh-2026-12-03/00-summary.md` and `{llamacpp,strata,sglang,checkpoints,freetoken}.md` with their `.verify.md` files
62. Local campaign reports, read 2026-12-03 - `reports/research/deepseek-v41/05-saturation-2026-12-03.md`, `08-thread-sweep-2026-12-03.md` and `09-ista225-2026-12-03.md`
63. Local frozen Strata trial, measured 2026-12-04 - `reports/research/deepseek-v41/11-strata-ista225-2026-12-04.md`
64. Local campaign reports, read 2026-12-05 - `reports/research/deepseek-v41/07-strata-2026-12-03.md`, `10-ista200-2026-12-04.md`, `19-sat512-2026-12-04.md`, `20-strata200-2026-12-04.md` and `23-others-2026-12-05.md`
65. Local NInfer stage record, measured 2026-12-05 - `tmp/workflows/deepseek-v41-others/ninfer.md`
66. Local hosted-API measurement, 2026-12-05 - `logs/api-quick-2026-12-05.log`
67. ISTA-DASLab model card, "Results" and "Available files" sections, read 2026-12-05 - https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF (local copy `tmp/workflows/deepseek-v41-comfort/ista-card.md`)
68. Local maximum-performance report, read 2026-12-06 - `reports/research/deepseek-v41/25-maxperf-2026-12-06.md`
69. Local context report, read 2026-12-06 - `reports/research/deepseek-v41/26-context-2026-12-06.md`
70. Local fixed-set quality report, read 2026-12-06 - `reports/research/deepseek-v41/27-quality-2026-12-06.md`
71. Local Qwen comparison report, read 2026-12-06 - `reports/research/deepseek-v41/28-qwen-2026-12-06.md`
72. Local 256-token records, measured 2026-12-07 - `tmp/workflows/single256/K1-256.md`, `T12-256.md` and `T8-256.md`, with `logs/comfort-K1-256.csv`, `logs/comfort-T12-256.csv` and `logs/comfort-T8-256.csv`; the recipe records the same numbers
73. Local agentic-task report, measured 2026-12-07 - `reports/research/deepseek-v41/29-agentic-2026-12-07.md`
