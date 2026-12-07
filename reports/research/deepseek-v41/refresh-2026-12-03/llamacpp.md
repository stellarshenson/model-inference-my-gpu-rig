# llama.cpp and its V4.1 forks for DeepSeek V4.1 Flash-1017 - refreshed 2026-12-03

Every web source was read on 2026-12-03. Labels: **measured** (by whom, on which hardware), **claimed** (stated without a published method), **estimate** (derived here, arithmetic shown). GGUF tensor sizes marked measured were read from the first shard of each split with a local GGUF header parser; only the first 7 MB of each shard was downloaded.

## Verdict

- **Supported on this rig: yes, with one unverified step.** Upstream llama.cpp carries the `deepseek41` architecture since PR #31086 (merged 2026-10-25), including the 1017 checkpoint, Engram, the dedicated KV cache and DSpark. llama.cpp CUDA has run on this host before (gpt-oss-120b MXFP4, 242 tok/s bs=1, E24-H81), and a coherent V4.1-Flash-1017 run on exactly this card model (RTX PRO 6000 Max-Q, 97,887 MiB) is measured with a 1-bit Unsloth GGUF. The unverified step is the 4-bit GGUF with the Q6_K Engram swap on sm_120 under WSL2; no public run of that combination exists.
- **Best checkpoint**: `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`, `UD-Q4_K_XL`, revision `dfcee0ec8d6b874c6663eca0fc55d90ab32534c8`. All 40 expert layers are MXFP4, bit-exact from the official checkpoint (288.78 GB measured); the Engram table is MXFP8 (202.76 GB measured). It is the only published file that both keeps every tensor at or above 3 bits and is convertible to a working stock-master layout (by replacing the MXFP8 Engram with the Q6_K table); the pure Q3_K_M published by mrfakename is 3-bit per tensor but was made with a stale converter and does not load.
- **Exact run path**: stock llama.cpp master `c1d37466` (2026-12-03), built per the local r9 recipe with CUDA 13.2.86 or newer; model shards 1-9 plus the standalone Q6_K Engram loaded with `--ple` (the MXFP8 table is silently misread by stock builds, issue #31385).
- **Single-user decode**: estimate **14.4 tok/s central (10.4-23.5)** on the PRO 6000 Max-Q, with **10 of 40 expert layers on the GPU** (`--n-cpu-moe 30`). Measured anchors, both 1-bit: 37.2 tok/s on this card model at `-ncmoe 9` (shi3z, 2026-10-31); 76.0 tok/s on a GCE 96 GB RTX PRO 6000 at `--n-cpu-moe 12` (hanxiao, read 2026-12-03). No measured 3-bit or 4-bit llama.cpp V4.1 report on one 96 GB Blackwell card was found.
- **Concurrency**: yes. llama-server has continuous batching on by default (`-cb`, `--cont-batching`) and the slot count is set by `-np N` / `--parallel N`. For a CPU-expert MoE the aggregate gain is modest because each sequence selects different experts; the engine does batch, it does not merge the expert reads.

Exact command for the recommended checkpoint:

```bash
# build (short form; full incantation in the project's r9 recipe)
git clone --depth 1 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES='120' -DGGML_CUDA_FA_ALL_QUANTS=ON -DLLAMA_CURL=OFF
cmake --build llama.cpp/build --config Release -j 60 --target llama-server llama-cli llama-bench

# model: 500.7 GB total, plus the 161.3 GB Q6_K Engram; keep shard 8 so the split stays complete
hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF --revision dfcee0ec8d6b874c6663eca0fc55d90ab32534c8 \
  --include "UD-Q4_K_XL/*" "engram/*Q6_K*" "mmproj-F16.gguf" \
  --local-dir /home/lab/.cache/models/ds41-1017

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
llama.cpp/build/bin/llama-server \
  -m /home/lab/.cache/models/ds41-1017/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf \
  --ple /home/lab/.cache/models/ds41-1017/engram/DeepSeek-V4.1-Flash-1017-engram-Q6_K.gguf_file \
  --mmproj /home/lab/.cache/models/ds41-1017/mmproj-F16.gguf \
  -ngl 99 -fit off -fa on --n-cpu-moe 30 \
  -ot 'per_layer_token_embd.weight=CPU' \
  -c 131072 -ub 512 -b 2048 \
  --load-mode mmap --lazy-mode on \
  --no-cache-prompt \
  --jinja --host 0.0.0.0 --port 8080
```

- `-fit off` avoids the `GGML_ASSERT(*cur_backend_id != -1)` in `common_fit_params` that one reporter hit with `--fit` on (issue #31385)
- `--no-cache-prompt` avoids the open prefix-reuse corruption, issue #30944; remove it when the issue closes
- `--mmproj` is needed only for image input
- `-np 4` adds four slots (with `-c 524288` for 128K each); drop to `-np 1` for one 1M-token session
- `--moe-cache-mib 5000` is an option, not in the command: it uses spare VRAM to cache hot CPU experts, unmeasured for deepseek41

Fallback if the `--ple` override does not load the Q6_K table in place of the MXFP8 shard: use the Unsloth fork `unslothai/llama.cpp` at branch `dsv41-mxfp8-pin` (PR #332, open) with the complete UD-Q4_K_XL, no `--ple`. That is the publisher's path and keeps the Engram bit-exact, but the fork is an open PR and its last test note names sm_100/B200, not sm_120.

Alternative for speed, stock master, no swap: UD-IQ3_XXS (394.7 GB) with `--n-cpu-moe 27`, estimate 19.3 tok/s central (13.9-31.6), 13 expert layers on the GPU. It contains 41.3 GB of IQ2_S/IQ2_XS/IQ2_XXS tensors measured, so it fails a literal no-2-bit-tensor reading.

## Changes since 2026-10-16

- **PR #28696 is closed unmerged** (2026-10-27). It was superseded before closing: it had grown from conversion-only to a full path, but the merge was instead **PR #31086 "model: DSV4.1 flash" by am17an, merged 2026-10-25**. That is the upstream inference support the 2026-09-15 note said did not exist.
- **PR #30817 by danielhanchen (Unsloth) is closed unmerged** (2026-10-27). It added 1017, MXFP8 Engram, DSpark and vision; upstream took the model through #31086 and the follow-up #31137 instead.
- **14 merged PRs touch `deepseek41`** between 2026-10-26 and 2026-12-03, including #31292 (context tests with partial offload), #32650 (fused indexer gating), #32669 (`.scale` tensors), #32795 (quantized indexer K in place, merged 2026-11-25), #33495 (indexer candidate mask memory, merged 2026-12-03). The model is actively maintained, not abandoned.
- **Conversion of the 1017 checkpoint works on master**: `conversion/deepseek41.py` implements `DeepseekV41Model`, writes `kv_source_layers`, Engram keys, MXFP4 experts bit-exact and the Engram table as BF16. PR #33510 (merged 2026-12-02) fixed FP8 block-scale recognition after #28898 broke it. A local conversion is ~640 GB because of the BF16 Engram (createthis, issue #31385).
- **New flags since October**: `--ple/--shard` for extra GGUF shards (build b12233+, claimed by Unsloth), `--moe-cache-mib` and `--moe-cache-cpu-share` for a GPU expert cache over CPU-resident experts, `--fit` defaults to on, `--n-cpu-moe`, `-ot`.
- **New open defects**: #30944 (single-token corruption when a cached prompt prefix is restored; still open, workaround `--no-cache-prompt`), #31385 (Unsloth MXFP8 Engram is silently misread as F8_E4M3 by b12233+; 8x RTX PRO 6000 decode 55-65 tok/s but gibberish), #31480 (Vulkan FA gibberish), #32197 (CPU/AMX scheduler abort), #32367 (UD-IQ1_M garbage on sm_120 with op offload, fixed by `--no-op-offload`).
- **ik_llama.cpp**: #2519 (NaN logits / illegal memory access with MXFP4 experts on sm_120) is still open; its last comment is 2026-10-15, one day before the cutoff, and no PR references a fix. #2611 "run-time repack (-rtr) corrupts DeepSeek v4.1 Flash output" was closed 2026-10-07, and the README now warns against `-rtr` for hybrid CPU/GPU MoE. PR #3055 (open 2026-12-01) is needed before ik can load Unsloth's 1017 GGUFs at all.
- **HF**: `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` appeared 2026-10-17, last modified 2026-11-15, 1.18M downloads; UD-Q4_K_XL 500.7 GB, UD-Q3_K_XL 485.1 GB, UD-IQ3_S 423.6 GB, UD-IQ3_XXS 394.7 GB, UD-Q8_K_XL 508.4 GB. `mrfakename` Q3_K_M/Q4_K_M exist but are stale (see Facts). ISTA-DASLab GSQ-RCO publishes only IQ1/IQ2 files, all below the 3-bit floor.
- **Measured reports**: coherent single-card llama.cpp runs exist for 1-bit GGUFs only (37.2 tok/s Max-Q, 76.0 tok/s GCE card). The only 4-bit llama.cpp run found on sm_120 hardware is the 8x RTX PRO 6000 report that produced gibberish. No V4.1 llama.cpp or ik_llama.cpp measurement under WSL2 was found.

## Facts

### Upstream llama.cpp state, read from the GitHub API and raw master on 2026-12-03

| Item | State | Label |
|---|---|---|
| Master commit | `c1d374661d60cfe7c5902daa29324c1c70aa4b1a` | measured (git ls-remote) |
| PR #31086 `model: DSV4.1 flash` | merged 2026-10-25, am17an | measured (API) |
| PR #28696 conversion + runtime, vcruz305 | closed unmerged 2026-10-27 | measured (API) |
| PR #30817 1017 + MXFP8, Unsloth | closed unmerged 2026-10-27 | measured (API) |
| PR #33316 `Support mxfp8 "pass-through"` | open, created 2026-11-29 | measured (API) |
| `conversion/deepseek41.py` | present; `DeepseekV41Model` writes Engram as BF16, experts as MXFP4 | measured (source read) |
| `--ple, --shard FNAME,...` | extra GGUF shards for the model; alias exists in `tools/server/README.md` | measured (source read) |
| `--moe-cache-mib N` | GPU cache for experts kept on CPU; default 0 (disabled) | measured (source read) |
| Continuous batching | default on; `-cb/--cont-batching`; slots `-np/--parallel N`, default 1 | measured (source read) |
| `-fit/--fit` | default on; adjusts unset args to free device memory | measured (source read) |

### Published GGUF checkpoints, sizes and tensor composition

All sizes are 10^9 bytes. Tensor types and per-layer sizes were read from the split headers (measured here); repository metadata is from the HF API.

| Repository | Revision | Last modified | File / quant | Total size | Composition |
|---|---|---|---|---|---|
| `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` | `dfcee0ec8d6b874c6663eca0fc55d90ab32534c8` | 2026-11-15 | `UD-Q4_K_XL`, 9 shards | 500.7 GB | all 40 expert layers MXFP4 288.78 GB; dense 9.17 GB (Q8_0 per publisher); Engram MXFP8 202.76 GB |
| same | same | same | `UD-Q3_K_XL`, 8 shards | 485.1 GB | MXFP4 218.99, Q3_K 15.57, IQ3_S 21.41, IQ3_XXS 6.94, IQ2_S 8.71, Q8_0 6.54, Q6_K 0.26, F32 0.47, BF16 3.42; Engram MXFP8 202.76 |
| same | same | same | `UD-IQ3_XXS`, 7 shards | 394.7 GB | MXFP4 72.19, Q3_K 54.50, IQ3_XXS 48.55, IQ2_S 29.02, IQ3_S 7.79, IQ2_XXS 7.01, Q8_0 8.29, IQ2_XS 5.24, Q6_K 0.26, F32 0.47, BF16 0.12; Engram Q6_K 161.28 |
| same | same | same | `UD-IQ3_S`, 8 shards | 423.6 GB | IQ2_S on layers 0-4 measured, then MXFP4/Q3_K/IQ3; Engram Q6_K 161.28 |
| same | same | same | standalone Engram | Q6_K 161.28, Q5_K 135.17, IQ4_NL 110.60, MXFP8 202.76 | `.gguf_file` names; load with `--ple` on b12233+ |
| `mrfakename/DeepSeek-V4.1-Flash-1017-GGUF` | `1df54e7d1b1e442051ad393ce871870a929f243e` | 2026-10-18 | `Q3_K_M` 347.3 GB, `Q4_K_M` 444.7 GB, `Q8_0` 508.0 GB | | converted 2026-10-17/18; the Q4_K_M fails to load on build 11997 with `array key not found: deepseek41.attention.kv_source_layers` (stale converter, issue #31385) |
| `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` | `65d53bc8be65123e255ff02f3ded958b6dbf54fd` | 2026-10-28 | IQ1_M main 120.7 GB + Engram 110.6; IQ2_XS main 155.2 GB; IQ2_XXS main 138.2 GB | | all quant types below the 3-bit floor; Engram IQ4_NL 110.6 GB separate |

Quality and sm_120 evidence:

- Unsloth reports top-1 agreement against the F32 reference, not KL numbers: 94.6-96.8% for the IQ3 variants, and a 0.3 pp (wiki1100) / 0.2 pp (long17k) gap between UD-Q4_K_XL and UD-Q8_K_XL (claimed, read 2026-12-03). KLD plots are published as images only.
- A third-party requirements page states 98.2% top-token for UD-Q4_K_XL and 94.6% for UD-IQ3_XXS (claimed, vramneeded.com, read 2026-12-03; method not shown).
- No publisher reports an sm_120 run of any of these files. The Unsloth guide tells users to build PR #30817; the live fork is PR #332, tested on sm_100/B200 per its own notes.
- 2-bit tensor content, measured from headers: UD-Q4_K_XL none; UD-Q3_K_XL 8.71 GB IQ2_S (3.1% of main bytes, in layers 2-4); UD-IQ3_S 14.51 GB IQ2_S (5.5%, layers 0-4); UD-IQ3_XXS 41.26 GB IQ2_S/IQ2_XS/IQ2_XXS (17.7%). Under a literal "no 2-bit tensor" reading, among the Unsloth files only UD-Q4_K_XL qualifies; the only other published pure 3-bit file is mrfakename Q3_K_M, which does not load.

### VRAM budget and expert layer count

Card: 97,887 MiB = 95.6 GiB = 102.6 GB; 90% fill limit = 92.4 GB (measured by the rig survey; above 90% CUDA oversubscription thrashed at 0.55x, E24-H83).

| Checkpoint | Non-expert resident | KV + buffers reserve | Expert budget | Expert layer size | Layers on GPU | Flag |
|---|---:|---:|---:|---:|---:|---|
| UD-Q4_K_XL | 10.4 GB | 4.5 GB | 77.5 GB | 7.219 GB | 10 (layers 30-39, 72.19 GB) | `--n-cpu-moe 30` |
| UD-Q3_K_XL + Q6_K Engram | 10.4 GB | 4.5 GB | 77.5 GB | 7.219, 5.839, 5.415 (suffix) | 11 (layers 29-39, 76.23 GB) | `--n-cpu-moe 29` |
| UD-IQ3_XXS | 8.89 GB | 4.5 GB | 79.0 GB | 4.742-6.299 | 13 (layers 27-39, 77.89 GB) | `--n-cpu-moe 27` |

- 11 Q4 expert layers need 79.4 GB and do not fit; 14 IQ3_XXS layers need 84.2 GB and do not fit
- The IQ3_XXS layout leaves 1.1 GB of headroom at the 90% limit; if the card is not empty, drop to `--n-cpu-moe 28` (12 layers)
- Host RAM: Q4_K_XL + Q6_K Engram is 459.2 GB = 427.7 GiB, under the 447-449 GiB measured available on 2026-10-16; the unswapped 500.7 GB = 466.3 GiB does not fit that figure. Either size exceeds the 256 GB host-RAM approval threshold.

### Decode estimate, PRO 6000 Max-Q alone

Same method as `03-fit-analysis.md`: per-token time = bytes read per tier divided by that tier's rate, plus non-bandwidth time. Dense bytes per token: Q4 9.73 GB (per-layer 9.03 measured + output head 0.70), IQ3_XXS 8.19 GB. Expert bytes per token: 6 of 384 experts per layer. Rates: VRAM 654 GB/s low / 1,150 GB/s high (E24-H81 and E22-H73, measured on this card); CPU-resident experts 50 / 112 GB/s (E24-H83 measured; 0.75 x 149.6 host read); O = 12 / 3 ms.

| Checkpoint | Low set | tok/s | High set | tok/s | Central |
|---|---|---:|---|---:|---:|
| UD-Q4_K_XL, 10 GPU layers | 14.88 + 1.72 + 67.7 + 12 = 96.3 ms | 10.4 | 8.46 + 0.98 + 30.2 + 3 = 42.6 ms | 23.5 | **14.4** |
| UD-Q3_K_XL, 11 GPU layers | 14.88 + 1.82 + 61.1 + 12 = 89.8 ms | 11.1 | 8.46 + 1.04 + 27.26 + 3 = 39.8 ms | 25.1 | **15.4** |
| UD-IQ3_XXS, 13 GPU layers | 12.52 + 1.86 + 45.76 + 12 = 72.1 ms | 13.9 | 7.12 + 1.06 + 20.43 + 3 = 31.6 ms | 31.6 | **19.3** |

Calibration: the same arithmetic on UD-IQ1_S at `-ncmoe 9` gives 37.6 tok/s central; shi3z measured 37.20 on this card model. The method is therefore calibrated on sm_120 for the llama.cpp CPU/GPU split.

Measured anchors (all 1-bit, all read 2026-12-03):

| Report | Hardware | Quant, flags | Result | Label |
|---|---|---|---|---|
| shi3z, 2026-10-31 | RTX PRO 6000 Max-Q 97,887 MiB, Ryzen 9 9950X, 123 GiB, build `5047748`, CUDA 12.9 | UD-IQ1_S, `llama-bench -p 512 -n 128`, `-ncmoe 9` to `40` | 37.20 t/s at `-ncmoe 9` (95.2 GB VRAM); 14.51 at `-ncmoe 40`; 34.92 at 10; prefill 213 t/s | measured |
| hanxiao, recipe read 2026-12-03 | GCE RTX PRO 6000 96 GB, 180 GiB RAM, Unsloth build `b12858-mix` | UD-IQ1_S + DSpark Q8_0, `--n-cpu-moe 12`, q4_0 KV, 131K ctx | 76.0 t/s decode without speculation, 67.7 with; prefill 679-691 t/s | measured |
| dashuyige, issue #31385, 2026-11-17 | 8x RTX PRO 6000 96 GB, builds b12110-b12244 | UD-Q4_K_XL with MXFP8 Engram, `-ngl 99 --fit off` | 55-65 t/s decode, gibberish output; all 9 shard hashes verified | measured |

- The 76.0 tok/s GCE number is twice the Max-Q number at a comparable split; the GCE card is not power-limited and has 180 GiB RAM, so it does not transfer to the Max-Q at 300 W
- No report measures a 3-bit or 4-bit V4.1 GGUF at above 55 tok/s with correct output on any Blackwell card

### ik_llama.cpp state

| Item | State | Label |
|---|---|---|
| V4.1 support | PR #2455 merged 2026-09-21; vision PR #2545 merged 2026-10-06 | measured (prior report, API) |
| `deepseek41` work since October | #2743 SWA-bounded replay (2026-10-26), #2779/#2787 drop dense masks, #2791 reuse decode graph (2026-10-29), #2840 reuse selected rows (2026-11-05), #2878 separate builder default (2026-11-10), #2901 MoE combine on CPU with `-ot 'ffn_.*_exps=CPU'`, #2853 `--ngram-file` (2026-11-19) | measured (PR list) |
| Issue #2519, NaN/illegal access with MXFP4 experts on sm_120 | open; last comment 2026-10-15; no linked fix PR | measured (API) |
| Issue #2611, `-rtr` corrupts V4.1 output | closed 2026-10-07; README warns: do not use `-rtr` when experts stay on the CPU because k-quants have no CUDA row-interleaved kernel | measured (API, README) |
| PR #3055, load Unsloth GGUFs (`ple.*` Engram layout) | open, created 2026-12-01 | measured (search) |
| 1017 run on sm_120 | none reported | measured (no result) |

Current ik_llama.cpp flags for MoE expert offload, per its README: `-ngl 99` (or `N`), `-ot 'ffn_.*_exps=CPU'`, `-ncmoe N`, `-fa on`, `--swa-compress` for V4.1 prefill, and **no `-rtr`** while any expert tensor stays on the CPU. For a partial GPU placement use per-layer overrides (`-ot "blk\.(3[0-9])\.ffn_.*_exps=CUDA0"`). The engine cannot load the Unsloth 1017 files until #3055 merges, and #2519 makes MXFP4 experts on sm_120 unsafe, so it is blocked for this checkpoint on this card today.

## Open questions

1. Does `--ple` actually replace the model's MXFP8 Engram shard with the Q6_K table on current master, with shard 8 present and with it absent? Unsloth documents the override; it was not run here. Check: load one shard set twice, once with `--ple`, once without, and compare a fixed prompt's logits.
2. Is UD-Q4_K_XL coherent on sm_120 once the MXFP8 table is out of the path? The only sm_120 run of that file produced gibberish with the table misread; no run without it is published.
3. Does issue #30944 (prefix-cache corruption) still reproduce on master `c1d37466` with the Q6_K Engram, or is PR #31292 sufficient? One tester reported correct output on b12375, the issue remains open.
4. Does `--moe-cache-mib` (say 5 GB) raise decode for deepseek41 by caching hot CPU experts in the spare VRAM? Unmeasured; the feature has many follow-up PRs still open.
5. Is the dsv4 KV cache small enough at 131K and 1M to keep the 10-layer layout under the 90% fill limit? The official figure is 890 B/token; llama.cpp's dedicated cache size was not measured.
6. Can ik_llama.cpp load a mainline-converted 1017 GGUF (not the Unsloth one), and does #2519 spare IQ3/Q3 experts while only MXFP4 experts stay on the CPU? No test exists.
7. Would a self-conversion of the official 510 GB checkpoint to Q3_K_M (pure, no 2-bit tensor) fit the 1.1 TB disk alongside the source? The BF16 Engram makes the intermediate ~640 GB, so source plus intermediate does not fit; converting to a quantized Engram directly was not tested.

## Sources (URL, read 2026-12-03)

Web:

1. llama.cpp PR #31086, model: DSV4.1 flash (merged 2026-10-25) - https://github.com/ggml-org/llama.cpp/pull/31086
2. llama.cpp PR #28696 (closed unmerged 2026-10-27) - https://github.com/ggml-org/llama.cpp/pull/28696
3. llama.cpp PR #30817, 1017 + MXFP8, Unsloth (closed unmerged 2026-10-27) - https://github.com/ggml-org/llama.cpp/pull/30817
4. llama.cpp PR #33316, mxfp8 pass-through (open) - https://github.com/ggml-org/llama.cpp/pull/33316
5. llama.cpp PR #33510, FP8 block scales in the scale check (merged 2026-12-02) - https://github.com/ggml-org/llama.cpp/pull/33510
6. llama.cpp PR #33495, deepseek41 indexer candidate mask (merged 2026-12-03) - https://github.com/ggml-org/llama.cpp/pull/33495
7. llama.cpp issue #31385, DeepSeek-V4.1-Flash-1017 GGUF issues - https://github.com/ggml-org/llama.cpp/issues/31385
8. llama.cpp issue #30944, cached prompt prefix corruption - https://github.com/ggml-org/llama.cpp/issues/30944
9. llama.cpp issue #32367, UD-IQ1_M garbage on sm_120 with op offload - https://github.com/ggml-org/llama.cpp/issues/32367
10. llama.cpp issue #28581, IQ3_S garbage on RTX 5060 Ti (CUDA 13.2 compiler bug) - https://github.com/ggml-org/llama.cpp/issues/28581
11. llama.cpp issue #31480, Vulkan FA gibberish (title read; not used for a claim) - https://github.com/ggml-org/llama.cpp/issues/31480
12. llama.cpp converter, `conversion/deepseek41.py` - https://github.com/ggml-org/llama.cpp/blob/master/conversion/deepseek41.py
13. llama.cpp argument parser, `common/arg.cpp` and `common/common.h` - https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp
14. llama.cpp server README (`--ple/--shard`, `--moe-cache-mib`, `-np`) - https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
15. Unsloth GGUF repository and API - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF , https://huggingface.co/api/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF?blobs=true
16. Unsloth Engram README (swap procedure, `--ple`, MXFP8 misread) - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/blob/main/engram/README.md
17. Unsloth run guide (sizes, requirements, quality claims, build instructions) - https://unsloth.ai/docs/models/deepseek-v4.1-flash
18. Unsloth fork PR #332, `dsv41-mxfp8-pin` (open) - https://github.com/unslothai/llama.cpp/pull/332
19. ik_llama.cpp issue #2519, NaN/illegal access with MXFP4 experts on sm_120 - https://github.com/ikawrakow/ik_llama.cpp/issues/2519
20. ik_llama.cpp PR #3055, load Unsloth GGUFs (open) - https://github.com/ikawrakow/ik_llama.cpp/pull/3055
21. ik_llama.cpp issue #2611, `-rtr` corrupts V4.1 - https://github.com/ikawrakow/ik_llama.cpp/issues/2611
22. ik_llama.cpp README (flags, `-rtr` warning, release notes) - https://github.com/ikawrakow/ik_llama.cpp
23. shi3z, 1-bit GGUF on one Blackwell card, 2026-10-31 - https://github.com/shi3z/deepseekv4.1-a100-custom/blob/1389c9aec45f074dfc647ad6bb6e71111f23083d/results/gguf_iq1s_zeta/README.md
24. hanxiao, GCE 96 GB DeepSeek-V4.1 recipe - https://github.com/hanxiao/low-budget-high-performance/blob/main/recipes/g4-full.md
25. mrfakename GGUF repository API - https://huggingface.co/api/models/mrfakename/DeepSeek-V4.1-Flash-1017-GGUF?blobs=true
26. ISTA-DASLab GSQ-RCO repository API - https://huggingface.co/api/models/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF?blobs=true
27. Official checkpoint - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
28. vramneeded.com, V4.1 fit table and top-token claims - https://vramneeded.com/models/deepseek-v4-1-flash-1017/

Local (paths relative to `/home/lab/workspace/learning/projects/gpu-benchmark`):

- L1. `reports/research/deepseek-v41/03-fit-analysis.md` - bandwidth tiers, VRAM fill limit, host RAM
- L2. `reports/research/deepseek-v41/04-verify-rank2.md` and `04-verify-rank3.md` - WSL2 constraints, pinned memory
- L3. `.claude/skills/my-gpu/references/recipes/r9-llamacpp-build-recipe.md` - llama.cpp CUDA build on this host
- L4. `.claude/skills/my-gpu/SKILL.md` - measured E24 figures, `--n-cpu-moe` behavior, driver 616.92
- L5. `/tmp/ggufhdr_tools/gguf_scan.py`, `gguf_agg.py`, `gguf_typebylayer.py` with first-shard downloads under `/tmp/ggufhdr/` - the tensor-size and quant-type measurements in this report

<!-- complete -->
